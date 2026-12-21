"""Tests for Hilbert-envelope, AWI, and unbalanced-OT seismic misfits."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from substrax.testing.accuracy import assert_forward_error

from calibrax.metrics import MetricRegistry
from calibrax.metrics.functional.seismic import (
    seismic_awi_misfit,
    seismic_envelope_misfit,
    seismic_unbalanced_ot_misfit,
)


def _ricker(t: jax.Array, f0: float, t0: float) -> jax.Array:
    """Zero-phase Ricker wavelet centered at ``t0``."""
    u = jnp.pi * jnp.asarray(f0, dtype=t.dtype) * (t - jnp.asarray(t0, dtype=t.dtype))
    u2 = u * u
    return (jnp.ones((), dtype=t.dtype) - jnp.asarray(2.0, dtype=t.dtype) * u2) * jnp.exp(-u2)


class TestSeismicEnvelopeAwiAndUnbalancedOT:
    """Verify cycle-skip resistance, analytic identities, AD, and strict dtype safety."""

    def test_envelope_misfit_exact_analytic_envelope_and_zero_trace_ad(self) -> None:
        """Hilbert envelope of a pure cosine equals constant amplitude; zero-trace grad is finite."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            n = 64
            k = jnp.arange(n, dtype=jnp.float64)
            # Exact periodic tone: |z(k)| == amp everywhere.
            c1 = 2.0 * jnp.cos(2.0 * jnp.pi * 5.0 * k / n)
            c2 = 3.5 * jnp.cos(2.0 * jnp.pi * 5.0 * k / n + 0.7)
            val = seismic_envelope_misfit(c1, c2, power=1.0)
            assert_forward_error(
                val,
                jnp.asarray((2.0 - 3.5) ** 2, dtype=jnp.float64),
                condition=20.0,
                what="cosine amplitude envelope misfit",
            )
            val_sq = seismic_envelope_misfit(c1, c2, power=2.0)
            assert_forward_error(
                val_sq,
                jnp.asarray((4.0 - 12.25) ** 2, dtype=jnp.float64),
                condition=20.0,
                what="cosine energy envelope misfit",
            )
            assert float(seismic_envelope_misfit(c1, c1)) == 0.0

            # Zero trace must produce finite zero gradient (safe_sqrt guard).
            zeros = jnp.zeros((2, n), dtype=jnp.float64)
            g_zero = jax.grad(lambda p: seismic_envelope_misfit(p, zeros))(zeros)
            assert float(jnp.max(jnp.abs(g_zero))) == 0.0

    def test_awi_misfit_exact_quadratic_shift_convexity_and_ad(self) -> None:
        """AWI matching filter on shifted deltas yields exact 0.5 * shift^2 and convex shift basin."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            dt = 0.02
            n = 64
            # Impulse at index 10 vs shifted impulse at index 16 -> exact lag = 6 * dt.
            p_imp = jnp.zeros((n,), dtype=jnp.float64).at[10].set(1.0)
            d_imp = jnp.zeros((n,), dtype=jnp.float64).at[16].set(1.0)
            awi_imp = seismic_awi_misfit(p_imp, d_imp, reg=1e-4, dt=dt, normalized=True)
            assert_forward_error(
                awi_imp,
                jnp.asarray(0.5 * (6.0 * dt) ** 2, dtype=jnp.float64),
                condition=50.0,
                what="AWI exact impulse time-shift misfit",
            )
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            assert (
                abs(float(seismic_awi_misfit(p_imp, p_imp, reg=1e-4, dt=dt)))
                <= 30.0 * (dt**2) * u_64
            )

            # Cycle-skipped Ricker wavelets: AWI grows monotonically with time shift.
            t = jnp.arange(128, dtype=jnp.float64) * 0.01
            obs = _ricker(t, 12.0, 0.5)
            misfits = [
                float(seismic_awi_misfit(_ricker(t, 12.0, 0.5 + s), obs, reg=1e-2, dt=0.01))
                for s in (0.0, 0.05, 0.12, 0.20)
            ]
            assert misfits[0] < misfits[1] < misfits[2] < misfits[3]

            # Exact reverse-mode grad matches jacfwd and Richardson-extrapolated FD (O(h^4)).
            pred = jnp.stack([_ricker(t, 12.0, 0.58), _ricker(t, 12.0, 0.44)])
            targ = jnp.stack([obs, obs])

            def awi_fn(p: jax.Array) -> jax.Array:
                return seismic_awi_misfit(p, targ, reg=1e-2, dt=0.01)

            g_awi = jax.grad(awi_fn)(pred)
            jf_awi = jax.jacfwd(awi_fn)(pred)
            assert_forward_error(g_awi, jf_awi, condition=50.0, what="AWI grad vs jacfwd")
            h1, h2 = 1e-3, 5e-4
            e1 = jnp.zeros_like(pred).at[0, 58].set(h1)
            e2 = jnp.zeros_like(pred).at[0, 58].set(h2)
            d1 = (float(awi_fn(pred + e1)) - float(awi_fn(pred - e1))) / (2.0 * h1)
            d2 = (float(awi_fn(pred + e2)) - float(awi_fn(pred - e2))) / (2.0 * h2)
            fd_entry = (4.0 * d2 - d1) / 3.0
            assert_forward_error(
                g_awi[0, 58],
                jnp.asarray(fd_entry, dtype=jnp.float64),
                condition=500.0,
                what="AWI grad vs Richardson FD",
            )

    def test_unbalanced_ot_misfit_zero_identity_shift_monotonicity_and_ad(self) -> None:
        """Unbalanced OT seismic misfit is 0 at p==t, monotone in shift, and differentiable."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            t = jnp.arange(32, dtype=jnp.float64) * 0.05
            obs = _ricker(t, 4.0, 0.6)
            same = seismic_unbalanced_ot_misfit(
                obs, obs, epsilon=0.05, rho=1.0, dt=0.05, max_iterations=400, tol=1e-11
            )
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            assert abs(float(same)) <= 30.0 * float(jnp.sum(jnp.abs(obs)) + 1.0) * u_64

            # Amplitude mismatch + shift: stays strictly positive and grows with shift.
            m_small = float(
                seismic_unbalanced_ot_misfit(
                    _ricker(t, 4.0, 0.68), obs, epsilon=0.05, rho=1.0, dt=0.05, tol=1e-10
                )
            )
            m_large = float(
                seismic_unbalanced_ot_misfit(
                    _ricker(t, 4.0, 0.90), obs, epsilon=0.05, rho=1.0, dt=0.05, tol=1e-10
                )
            )
            assert 0.0 < m_small < m_large

            # Reverse-mode grad matches jacfwd and an independent unrolled fixed-point oracle
            # (differentiating directly through log-domain Sinkhorn iterations without envelope
            # stop_gradient, eliminating finite-difference truncation/stopping noise).
            t_ad = jnp.arange(16, dtype=jnp.float64) * 0.1
            obs_ad = _ricker(t_ad, 3.0, 0.6)
            pred_ad = _ricker(t_ad, 3.0, 0.75)

            def uot_fn(p: jax.Array) -> jax.Array:
                return seismic_unbalanced_ot_misfit(
                    p, obs_ad, epsilon=0.1, rho=0.8, dt=0.1, max_iterations=1000, tol=1e-14
                )

            g = jax.grad(uot_fn)(pred_ad)
            jf = jax.jacfwd(uot_fn)(pred_ad)

            cost_ad = jnp.asarray(0.5, dtype=jnp.float64) * (t_ad[:, None] - t_ad[None, :]) ** 2
            eps_v = jnp.asarray(0.1, dtype=jnp.float64)
            rho_v = jnp.asarray(0.8, dtype=jnp.float64)
            tau_v = rho_v / (rho_v + eps_v)

            def _unrolled_uot_core(mu_in: jax.Array, nu_in: jax.Array) -> jax.Array:
                la, lb = jnp.log(mu_in), jnp.log(nu_in)

                def _step(
                    carry: tuple[jax.Array, jax.Array], _: None
                ) -> tuple[tuple[jax.Array, jax.Array], None]:
                    _f_c, g_c = carry
                    f_n = (
                        -tau_v
                        * eps_v
                        * jax.nn.logsumexp(lb[None, :] + (g_c[None, :] - cost_ad) / eps_v, axis=1)
                    )
                    g_n = (
                        -tau_v
                        * eps_v
                        * jax.nn.logsumexp(la[:, None] + (f_n[:, None] - cost_ad) / eps_v, axis=0)
                    )
                    return (f_n, g_n), None

                (f_u, g_u), _ = jax.lax.scan(
                    _step, (jnp.zeros_like(mu_in), jnp.zeros_like(nu_in)), None, length=400
                )
                return (
                    -rho_v * jnp.sum(mu_in * jnp.exp(-f_u / rho_v))
                    - rho_v * jnp.sum(nu_in * jnp.exp(-g_u / rho_v))
                    - eps_v
                    * jnp.sum(
                        mu_in[:, None]
                        * nu_in[None, :]
                        * jnp.exp((f_u[:, None] + g_u[None, :] - cost_ad) / eps_v)
                    )
                )

            def _unrolled_seismic_uot(p: jax.Array) -> jax.Array:
                pp, tp = jax.nn.softplus(p), jax.nn.softplus(obs_ad)
                pn, tn = jax.nn.softplus(-p), jax.nn.softplus(-obs_ad)
                half = jnp.asarray(0.5, dtype=jnp.float64)
                d_pos = _unrolled_uot_core(pp, tp) - half * (
                    _unrolled_uot_core(pp, pp) + _unrolled_uot_core(tp, tp)
                )
                d_neg = _unrolled_uot_core(pn, tn) - half * (
                    _unrolled_uot_core(pn, pn) + _unrolled_uot_core(tn, tn)
                )
                return d_pos + d_neg

            g_unrolled = jax.grad(_unrolled_seismic_uot)(pred_ad)
            grad_cancel_cond = float(
                jnp.sum(jax.nn.softplus(pred_ad)) / jnp.linalg.norm(g_unrolled)
            )
            assert_forward_error(
                g, jf, condition=grad_cancel_cond, what="UOT seismic grad vs jacfwd"
            )
            assert_forward_error(
                g,
                g_unrolled,
                condition=grad_cancel_cond,
                what="UOT seismic envelope grad vs unrolled fixed-point",
            )

    def test_nan_inf_propagation_odd_hilbert_and_option_variants(self) -> None:
        """NaN/Inf propagate cleanly; odd Hilbert, AWI normalized=False, and UOT modes work."""
        with jax.enable_x64(True):
            valid = jnp.sin(jnp.linspace(0.0, 2.0 * jnp.pi, 17, dtype=jnp.float64))
            nan_tr = valid.at[3].set(jnp.nan)
            inf_tr = valid.at[3].set(jnp.inf)

            # Envelope odd-length Hilbert + power=1.5 NaN propagation (not swallowed as 0).
            assert float(seismic_envelope_misfit(valid, valid, power=1.5)) == 0.0
            assert bool(jnp.isnan(seismic_envelope_misfit(nan_tr, nan_tr, power=1.5)))
            assert bool(jnp.isnan(seismic_envelope_misfit(nan_tr, valid, power=1.5)))

            # AWI normalized=False and NaN/Inf propagation in either argument.
            assert float(seismic_awi_misfit(valid, jnp.roll(valid, 2), normalized=False)) > 0.0
            assert bool(jnp.isnan(seismic_awi_misfit(nan_tr, valid)))
            assert bool(jnp.isnan(seismic_awi_misfit(valid, nan_tr)))
            assert bool(jnp.isnan(seismic_awi_misfit(inf_tr, valid)))

            # UOT "softplus" and "nonnegative" normalization modes.
            pos_a = jnp.abs(valid[:12]) + 0.1
            pos_b = jnp.roll(pos_a, 2)
            assert (
                float(
                    seismic_unbalanced_ot_misfit(
                        valid[:12], jnp.roll(valid[:12], 2), normalization="softplus", dt=0.1
                    )
                )
                > 0.0
            )
            assert (
                float(
                    seismic_unbalanced_ot_misfit(pos_a, pos_b, normalization="nonnegative", dt=0.1)
                )
                > 0.0
            )

    def test_registrations_and_validation_errors(self) -> None:
        """All 3 new seismic misfits are registered and reject invalid hyperparameters."""
        registry = MetricRegistry()
        for name in (
            "seismic_envelope_misfit",
            "seismic_awi_misfit",
            "seismic_unbalanced_ot_misfit",
        ):
            assert registry.has(name)
        tr = jnp.ones((16,), dtype=jnp.float32)
        with pytest.raises(ValueError, match="power"):
            seismic_envelope_misfit(tr, tr, power=0.0)
        with pytest.raises(ValueError, match="reg"):
            seismic_awi_misfit(tr, tr, reg=-1.0)
        with pytest.raises(ValueError, match="dt"):
            seismic_awi_misfit(tr, tr, dt=0.0)
        with pytest.raises(ValueError, match="normalization"):
            seismic_unbalanced_ot_misfit(tr, tr, normalization="unknown")
