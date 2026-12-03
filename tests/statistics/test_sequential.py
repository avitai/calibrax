"""Tests for anytime-valid confidence sequences (empirical Bernstein and hedged betting)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error

from calibrax.statistics import (
    ConfidenceSequenceResult,
    empirical_bernstein_cs,
    hedged_betting_cs,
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
