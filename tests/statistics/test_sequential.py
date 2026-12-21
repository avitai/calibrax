"""Tests for anytime-valid confidence sequences (empirical Bernstein and hedged betting)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import binom as _scipy_binom, norm as _scipy_norm
from substrax.testing.accuracy import assert_forward_error

from calibrax.statistics import (
    calibration_e_process,
    CalibrationEProcessResult,
    ConfidenceSequenceResult,
    empirical_bernstein_cs,
    hedged_betting_cs,
    hoeffding_bentkus_upper_bound,
    wsr_upper_bound,
)


def test_empirical_bernstein_cs_monotone_and_jit_vmap() -> None:
    """Empirical Bernstein CS produces monotone bounds in [0, 1] under jit and vmap."""
    rng = np.random.default_rng(7)
    stream = jnp.asarray(rng.binomial(1, 0.7, size=120), dtype=jnp.float32)

    eager = empirical_bernstein_cs(stream, alpha=0.05)
    assert isinstance(eager, ConfidenceSequenceResult)
    assert eager.lower.shape == (120,)
    assert eager.upper.shape == (120,)
    assert eager.running_mean.shape == (120,)
    assert bool(jnp.all((eager.lower >= 0.0) & (eager.lower <= eager.upper) & (eager.upper <= 1.0)))
    assert bool(jnp.all(jnp.diff(eager.lower) >= -1e-7))
    assert bool(jnp.all(jnp.diff(eager.upper) <= 1e-7))
    assert float(eager.lower[-1]) <= 0.7 <= float(eager.upper[-1])

    jitted = jax.jit(lambda x: empirical_bernstein_cs(x, alpha=0.05))(stream)
    np.testing.assert_allclose(
        np.asarray(jitted.lower), np.asarray(eager.lower), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(jitted.upper), np.asarray(eager.upper), rtol=1e-6, atol=1e-6
    )

    batch = jnp.asarray(rng.uniform(0.2, 0.8, size=(4, 50)), dtype=jnp.float32)
    vmapped = jax.vmap(lambda x: empirical_bernstein_cs(x, alpha=0.1))(batch)
    assert vmapped.lower.shape == (4, 50)
    assert vmapped.upper.shape == (4, 50)


def test_empirical_bernstein_cs_float32_matches_float64_reference() -> None:
    """Float32 empirical Bernstein CS meets LAPACK forward-error bound against float64 reference."""
    rng = np.random.default_rng(42)
    raw = rng.beta(3.0, 2.0, size=60)
    res_f32 = empirical_bernstein_cs(jnp.asarray(raw, dtype=jnp.float32), alpha=0.05)
    with jax.enable_x64(True):
        res_f64 = empirical_bernstein_cs(jnp.asarray(raw, dtype=jnp.float64), alpha=0.05)
    assert_forward_error(
        res_f32.running_mean,
        res_f64.running_mean,
        condition=60.0,
        what="empirical_bernstein_cs running_mean",
    )
    assert_forward_error(
        res_f32.lower,
        res_f64.lower,
        condition=200.0,
        what="empirical_bernstein_cs lower bound",
    )


def test_hedged_betting_cs_monotone_tighter_and_jit_vmap() -> None:
    """Hedged betting CS is monotone, jit/vmap-compatible, and covers the true mean."""
    rng = np.random.default_rng(19)
    stream = jnp.asarray(rng.binomial(1, 0.65, size=200), dtype=jnp.float32)

    eb = empirical_bernstein_cs(stream, alpha=0.05)
    hb = hedged_betting_cs(stream, alpha=0.05, grid_size=201)
    assert hb.lower.shape == (200,)
    assert hb.upper.shape == (200,)
    assert bool(jnp.all((hb.lower >= 0.0) & (hb.lower <= hb.upper) & (hb.upper <= 1.0)))
    assert bool(jnp.all(jnp.diff(hb.lower) >= -1e-7))
    assert bool(jnp.all(jnp.diff(hb.upper) <= 1e-7))
    assert float(hb.lower[-1]) <= 0.65 <= float(hb.upper[-1])
    # Hedged capital CS should be no wider (and typically tighter) than empirical Bernstein at n=200.
    assert float(hb.upper[-1] - hb.lower[-1]) <= float(eb.upper[-1] - eb.lower[-1]) + 0.05

    jitted = jax.jit(lambda x: hedged_betting_cs(x, alpha=0.05, grid_size=101))(stream)
    assert jitted.lower.shape == (200,)
    batch = jnp.asarray(rng.binomial(1, 0.5, size=(3, 40)), dtype=jnp.float32)
    vmapped = jax.vmap(lambda x: hedged_betting_cs(x, alpha=0.1, grid_size=51))(batch)
    assert vmapped.lower.shape == (3, 40)


def test_confidence_sequences_anytime_valid_type_i_error_monte_carlo() -> None:
    """Empirical anytime miscoverage over independent streams respects nominal alpha + 3*SE."""
    rng = np.random.default_rng(2026)
    alpha = 0.05
    n_trials = 300
    horizon = 80
    true_mean = 0.35
    draws = jnp.asarray(rng.binomial(1, true_mean, size=(n_trials, horizon)), dtype=jnp.float32)

    eb = jax.jit(jax.vmap(lambda x: empirical_bernstein_cs(x, alpha=alpha)))(draws)
    hb = jax.jit(jax.vmap(lambda x: hedged_betting_cs(x, alpha=alpha, grid_size=101)))(draws)

    eb_ever_missed = np.asarray(jnp.any((eb.lower > true_mean) | (eb.upper < true_mean), axis=1))
    hb_ever_missed = np.asarray(jnp.any((hb.lower > true_mean) | (hb.upper < true_mean), axis=1))

    eb_rate = float(eb_ever_missed.mean())
    hb_rate = float(hb_ever_missed.mean())
    se = float(np.sqrt(alpha * (1.0 - alpha) / n_trials))
    assert eb_rate <= alpha + 3.0 * se
    assert hb_rate <= alpha + 3.0 * se


def test_confidence_sequences_validation_and_empty_inputs() -> None:
    """Invalid alpha/c_max/grid_size raise ValueError; out-of-[0, 1] entries yield NaN."""
    with pytest.raises(ValueError, match="alpha"):
        empirical_bernstein_cs(jnp.array([0.5]), alpha=0.0)
    with pytest.raises(ValueError, match="c_max"):
        empirical_bernstein_cs(jnp.array([0.5]), c_max=1.0)
    with pytest.raises(ValueError, match="grid_size"):
        hedged_betting_cs(jnp.array([0.5]), grid_size=2)
    with pytest.raises(ValueError, match="theta"):
        hedged_betting_cs(jnp.array([0.5]), theta=1.0)

    empty = empirical_bernstein_cs(jnp.zeros((0,), dtype=jnp.float32))
    assert empty.lower.shape == (0,)
    empty_hb = hedged_betting_cs(jnp.zeros((0,), dtype=jnp.float32))
    assert empty_hb.lower.shape == (0,)

    bad = empirical_bernstein_cs(jnp.array([0.2, 1.5, 0.4], dtype=jnp.float32))
    assert bool(jnp.all(jnp.isnan(bad.lower)))
    bad_hb = hedged_betting_cs(jnp.array([0.2, -0.1, 0.4], dtype=jnp.float32))
    assert bool(jnp.all(jnp.isnan(bad_hb.lower)))


def test_hoeffding_bentkus_upper_bound_accuracy_tightness_and_transforms() -> None:
    """Hoeffding-Bentkus matches SciPy inversion, beats plain Hoeffding, and traces cleanly."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        risks = jnp.array([0.0, 0.05, 0.15, 0.5], dtype=jnp.float64)
        n = 100
        delta = 0.05
        bounds = jax.jit(lambda r: hoeffding_bentkus_upper_bound(r, n, delta=delta))(risks)
        vmapped = jax.vmap(lambda r: hoeffding_bentkus_upper_bound(r, n, delta=delta))(risks)
        assert_forward_error(vmapped, bounds, condition=1.0, what="vmap HB bound")

        # Compare each bound against plain Hoeffding and verify exact p_HB(bound) <= delta.
        plain_hoeffding = np.minimum(
            1.0, np.asarray(risks) + np.sqrt(np.log(1.0 / delta) / (2 * n))
        )
        assert bool(np.all(np.asarray(bounds) <= plain_hoeffding + 1e-12))

        for r_hat, b_val in zip(np.asarray(risks), np.asarray(bounds), strict=True):
            k = int(np.ceil(n * r_hat))
            p_bentkus = min(1.0, np.e * float(_scipy_binom.cdf(k, n, b_val)))
            kl = (r_hat * np.log(r_hat / b_val) if r_hat > 0.0 else 0.0) + (
                (1.0 - r_hat) * np.log((1.0 - r_hat) / (1.0 - b_val)) if r_hat < 1.0 else 0.0
            )
            p_hoeff = float(np.exp(-n * kl))
            assert min(p_bentkus, p_hoeff) <= delta + 1e-12

    with pytest.raises(ValueError, match="n must be"):
        hoeffding_bentkus_upper_bound(0.1, 0)
    with pytest.raises(ValueError, match="delta"):
        hoeffding_bentkus_upper_bound(0.1, 10, delta=1.0)
    assert bool(jnp.isnan(hoeffding_bentkus_upper_bound(jnp.asarray(1.5), 10)))


def test_wsr_upper_bound_coverage_tightness_and_transforms() -> None:
    """One-sided WSR upper bound is valid in Monte Carlo, tight at low variance, and jit/vmap safe."""
    rng = np.random.default_rng(2027)
    delta = 0.05
    n_trials = 300
    n_cal = 100
    true_risk = 0.10
    draws = jnp.asarray(rng.binomial(1, true_risk, size=(n_trials, n_cal)), dtype=jnp.float32)

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        uppers = jax.jit(jax.vmap(lambda x: wsr_upper_bound(x, delta=delta, grid_size=201)))(draws)
    assert uppers.shape == (n_trials,)
    assert bool(jnp.all((uppers >= 0.0) & (uppers <= 1.0)))

    miscoverage = float(np.mean(np.asarray(uppers) < true_risk))
    se = float(np.sqrt(delta * (1.0 - delta) / n_trials))
    assert miscoverage <= delta + 3.0 * se

    # Zero losses yield a tight upper bound << 1; all-one losses yield 1.0; empty yields 1.0.
    assert float(wsr_upper_bound(jnp.zeros(100, dtype=jnp.float32), delta=0.05)) < 0.15
    assert float(wsr_upper_bound(jnp.ones(20, dtype=jnp.float32), delta=0.05)) == 1.0
    assert float(wsr_upper_bound(jnp.zeros((0,), dtype=jnp.float32), delta=0.05)) == 1.0
    assert bool(jnp.isnan(wsr_upper_bound(jnp.array([0.2, 1.5], dtype=jnp.float32))))


def test_calibration_e_process_lag_h_type_i_error_and_miscalibration_power() -> None:
    """Lag-h calibration e-process controls anytime Type-I error and detects bias & dispersion."""
    rng = np.random.default_rng(2028)
    alpha = 0.05
    n_trials = 250
    horizon = 150
    lag = 3

    # Construct lag-3 overlapping (MA(2)-correlated) uniform PITs:
    # every strided subsequence r + 3k is i.i.d. Uniform(0, 1), while adjacent steps overlap.
    z = rng.standard_normal((n_trials, horizon + lag - 1))
    ma = (z[:, :-2] + z[:, 1:-1] + z[:, 2:]) / np.sqrt(3.0)
    pit_null = jnp.asarray(_scipy_norm.cdf(ma), dtype=jnp.float32)

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        res_null = jax.jit(jax.vmap(lambda u: calibration_e_process(u, lag=lag, alpha=alpha)))(
            pit_null
        )
    assert isinstance(res_null, CalibrationEProcessResult)
    assert res_null.e_values.shape == (n_trials, horizon)
    ever_rejected = np.asarray(jnp.any(res_null.rejected, axis=1))
    type_i = float(np.mean(ever_rejected))
    se = float(np.sqrt(alpha * (1.0 - alpha) / n_trials))
    assert type_i <= alpha + 3.0 * se

    # Power against biased PITs (shifted right) and under-dispersed PITs (U-shaped Beta(0.3, 0.3)).
    pit_biased = jnp.asarray(rng.beta(4.0, 1.5, size=300), dtype=jnp.float32)
    pit_u_shaped = jnp.asarray(rng.beta(0.3, 0.3, size=300), dtype=jnp.float32)
    res_bias = calibration_e_process(pit_biased, lag=lag, alpha=alpha)
    res_disp = calibration_e_process(pit_u_shaped, lag=lag, alpha=alpha)
    assert bool(res_bias.rejected[-1])
    assert bool(res_disp.rejected[-1])

    empty = calibration_e_process(jnp.zeros((0,), dtype=jnp.float32), lag=2)
    assert empty.e_values.shape == (0,)
    bad = calibration_e_process(jnp.array([0.2, 1.2, 0.5], dtype=jnp.float32), lag=2)
    assert bool(jnp.all(jnp.isnan(bad.e_values)))
    with pytest.raises(ValueError, match="lag"):
        calibration_e_process(jnp.array([0.5]), lag=0)


def test_sequential_primitives_strict_dtype_promotion_int32_and_float64() -> None:
    """Sequential bounds and e-processes trace cleanly under strict dtype promotion."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        bin_i32 = jnp.array([0, 1, 0, 0, 1, 0, 0, 0], dtype=jnp.int32)
        ub_i32 = wsr_upper_bound(bin_i32, delta=0.1)
        assert ub_i32.dtype == jnp.float32
        assert 0.0 <= float(ub_i32) <= 1.0

        f64_vals = jnp.array([0.1, 0.2, 0.05, 0.15, 0.3, 0.1], dtype=jnp.float64)
        ub_f64 = wsr_upper_bound(f64_vals, delta=0.1)
        assert ub_f64.dtype == jnp.float64
        assert 0.0 <= float(ub_f64) <= 1.0

        ep_f64 = calibration_e_process(f64_vals, lag=2, alpha=0.05)
        assert ep_f64.e_values.dtype == jnp.float64
        assert bool(jnp.all(jnp.isfinite(ep_f64.e_values)))
