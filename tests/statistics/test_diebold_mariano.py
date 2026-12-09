"""Tests for ``diebold_mariano_test`` (Diebold-Mariano 1995; Harvey-Leybourne-Newbold 1997)."""

from __future__ import annotations

import math
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm, t as student_t, ttest_rel
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.statistics import diebold_mariano_test, DieboldMarianoResult


def _dm_stat_se_jax(
    a: jax.Array,
    b: jax.Array,
    *,
    horizon: int,
    hln_correction: bool,
    variance_estimator: str,
) -> tuple[jax.Array, jax.Array]:
    """Differentiable JAX transcription of DM (statistic, se) for condition numbers."""
    d = a - b
    n = d.shape[0]
    d_bar = jnp.mean(d)
    c = d - d_bar
    v_sum = jnp.sum(c * c)
    for k in range(1, horizon):
        w = 1.0 if variance_estimator == "rectangular" else 1.0 - k / horizon
        v_sum = v_sum + 2.0 * w * jnp.sum(c[k:] * c[:-k])
    se = jnp.sqrt(v_sum / float(n * n))
    if hln_correction:
        hln = math.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
        se = se / hln
    return d_bar / se, se


def _reference_hln_dm(
    losses_a: np.ndarray,
    losses_b: np.ndarray,
    *,
    horizon: int,
    hln_correction: bool,
    variance_estimator: str,
) -> tuple[float, float, float]:
    """Direct float64 reference following Harvey, Leybourne & Newbold (1997) Eqs. 3, 5, 9."""
    d = losses_a.astype(np.float64) - losses_b.astype(np.float64)
    n = d.size
    d_bar = float(np.mean(d))
    c = d - d_bar
    v_sum = float(np.sum(c * c))
    for k in range(1, horizon):
        w = 1.0 if variance_estimator == "rectangular" else 1.0 - k / horizon
        v_sum += 2.0 * w * float(np.sum(c[k:] * c[:-k]))
    v_hat = v_sum / float(n * n)
    se = math.sqrt(v_hat)
    if hln_correction:
        hln = math.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
        se = se / hln
    stat = d_bar / se
    p_val = (
        float(2.0 * student_t.sf(abs(stat), n - 1))
        if hln_correction
        else float(2.0 * norm.sf(abs(stat)))
    )
    return stat, p_val, se


class TestDieboldMarianoTest:
    """Exact verification against paired t-test, HLN (1997), and edge cases."""

    @pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
    def test_horizon_one_hln_matches_scipy_paired_t_test_exactly(
        self, alternative: Literal["two-sided", "greater", "less"]
    ) -> None:
        rng = np.random.default_rng(42)
        losses_a = rng.normal(loc=1.2, scale=0.4, size=35)
        losses_b = rng.normal(loc=1.45, scale=0.4, size=35)

        res = diebold_mariano_test(
            losses_a,
            losses_b,
            horizon=1,
            hln_correction=True,
            alternative=alternative,
        )
        sp_res = ttest_rel(losses_a, losses_b, alternative=alternative)
        sp_ci = sp_res.confidence_interval(confidence_level=0.95)

        assert res.df == 34
        assert res.horizon == 1
        with jax.enable_x64(True):
            a64 = jnp.asarray(losses_a, dtype=jnp.float64)
            b64 = jnp.asarray(losses_b, dtype=jnp.float64)
            kappa_t = mixed_condition_number(
                lambda x, y: _dm_stat_se_jax(
                    x, y, horizon=1, hln_correction=True, variance_estimator="rectangular"
                )[0],
                a64,
                b64,
            )
            kappa_se = mixed_condition_number(
                lambda x, y: _dm_stat_se_jax(
                    x, y, horizon=1, hln_correction=True, variance_estimator="rectangular"
                )[1],
                a64,
                b64,
            )
        assert_forward_error(
            np.float64(res.statistic), np.float64(sp_res.statistic), condition=kappa_t, what="DM t"
        )
        assert_forward_error(
            np.float64(res.p_value),
            np.float64(sp_res.pvalue),
            condition=max(kappa_t, 1.0),
            what="DM p",
        )
        if math.isfinite(sp_ci.low):
            assert_forward_error(
                np.float64(res.ci_lower),
                np.float64(sp_ci.low),
                condition=max(kappa_se, 1.0),
                what="DM ci_lo",
            )
        else:
            assert res.ci_lower == -math.inf
        if math.isfinite(sp_ci.high):
            assert_forward_error(
                np.float64(res.ci_upper),
                np.float64(sp_ci.high),
                condition=max(kappa_se, 1.0),
                what="DM ci_hi",
            )
        else:
            assert res.ci_upper == math.inf
        assert res.significant is (res.p_value < 0.05)

    @pytest.mark.parametrize("horizon", [2, 4, 6])
    @pytest.mark.parametrize("hln_correction", [True, False])
    @pytest.mark.parametrize("variance_estimator", ["rectangular", "bartlett"])
    def test_multistep_horizon_matches_hln_1997_reference(
        self,
        horizon: int,
        hln_correction: bool,
        variance_estimator: str,
    ) -> None:
        rng = np.random.default_rng(9)
        # Generate positively autocorrelated MA(h-1) loss differentials.
        eps = rng.normal(size=80 + horizon)
        ma_diff = np.convolve(eps, np.ones(horizon) / horizon, mode="valid")[:80] + 0.2
        losses_b = rng.uniform(0.5, 2.0, size=80)
        losses_a = losses_b + ma_diff

        res = diebold_mariano_test(
            losses_a,
            losses_b,
            horizon=horizon,
            hln_correction=hln_correction,
            variance_estimator=variance_estimator,  # type: ignore[arg-type]
        )
        ref_stat, ref_p, ref_se = _reference_hln_dm(
            losses_a,
            losses_b,
            horizon=horizon,
            hln_correction=hln_correction,
            variance_estimator=variance_estimator,
        )
        assert res.df == (79 if hln_correction else None)
        with jax.enable_x64(True):
            a64 = jnp.asarray(losses_a, dtype=jnp.float64)
            b64 = jnp.asarray(losses_b, dtype=jnp.float64)
            kappa_stat = mixed_condition_number(
                lambda x, y: _dm_stat_se_jax(
                    x,
                    y,
                    horizon=horizon,
                    hln_correction=hln_correction,
                    variance_estimator=variance_estimator,
                )[0],
                a64,
                b64,
            )
            kappa_se = mixed_condition_number(
                lambda x, y: _dm_stat_se_jax(
                    x,
                    y,
                    horizon=horizon,
                    hln_correction=hln_correction,
                    variance_estimator=variance_estimator,
                )[1],
                a64,
                b64,
            )
        assert_forward_error(
            np.float64(res.statistic),
            np.float64(ref_stat),
            condition=kappa_stat,
            what="multistep stat",
        )
        assert_forward_error(
            np.float64(res.p_value),
            np.float64(ref_p),
            condition=max(kappa_stat, 1.0),
            what="multistep p",
        )
        assert_forward_error(
            np.float64(res.se), np.float64(ref_se), condition=kappa_se, what="multistep se"
        )

    def test_nonpositive_rectangular_variance_returns_nan_while_bartlett_stays_positive(
        self,
    ) -> None:
        # Strongly alternating differences produce negative lag-1 autocovariance and
        # non-positive rectangular spectral variance at h = 2 (matches nci/scores HLN).
        t_idx = np.arange(12, dtype=np.float64)
        diffs = (-1.0) ** t_idx + 0.05
        losses_b = np.zeros_like(diffs)
        losses_a = diffs

        rect = diebold_mariano_test(losses_a, losses_b, horizon=2, variance_estimator="rectangular")
        assert math.isnan(rect.statistic)
        assert math.isnan(rect.p_value)
        assert math.isnan(rect.se)
        assert math.isnan(rect.ci_lower)
        assert math.isnan(rect.ci_upper)
        assert rect.significant is False

        bart = diebold_mariano_test(losses_a, losses_b, horizon=2, variance_estimator="bartlett")
        assert math.isfinite(bart.statistic)
        assert math.isfinite(bart.p_value)
        assert bart.se > 0.0

    def test_constant_differences_and_serialization_roundtrip(self) -> None:
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        res_eq = diebold_mariano_test(a, a, horizon=2)
        assert res_eq.statistic == 0.0
        assert res_eq.p_value == 1.0
        assert res_eq.se == 0.0
        assert res_eq.significant is False

        res_shift = diebold_mariano_test(a + 0.5, a, horizon=2, alternative="greater")
        assert res_shift.statistic == math.inf
        assert res_shift.p_value == 0.0
        assert res_shift.significant is True

        # JSON dict roundtrip via to_dict / from_dict.
        rng = np.random.default_rng(3)
        res = diebold_mariano_test(rng.normal(size=20), rng.normal(size=20), horizon=3)
        restored = DieboldMarianoResult.from_dict(res.to_dict())
        assert restored == res

    @pytest.mark.parametrize("n_obs", [1000, 10000])
    def test_float32_series_with_small_real_differential_matches_float64(self, n_obs: int) -> None:
        rng = np.random.default_rng(42)
        a64 = 1.0 + 1e-4 * rng.standard_normal(n_obs)
        b64 = a64 - 1e-4 - 1e-4 * rng.standard_normal(n_obs)
        a32 = a64.astype(np.float32)
        b32 = b64.astype(np.float32)

        dm32 = diebold_mariano_test(a32, b32)
        dm64 = diebold_mariano_test(a32.astype(np.float64), b32.astype(np.float64))
        sp = ttest_rel(a32.astype(np.float64), b32.astype(np.float64))

        assert dm32.significant is True
        assert dm32.se > 0.0
        assert dm32.statistic == dm64.statistic
        assert dm32.p_value == dm64.p_value
        with jax.enable_x64(True):
            kappa_f32 = mixed_condition_number(
                lambda x, y: _dm_stat_se_jax(
                    x, y, horizon=1, hln_correction=True, variance_estimator="rectangular"
                )[0],
                jnp.asarray(a32, dtype=jnp.float64),
                jnp.asarray(b32, dtype=jnp.float64),
            )
        assert_forward_error(
            np.float64(dm32.statistic),
            np.float64(sp.statistic),
            condition=kappa_f32,
            what=f"float32 DM t (n={n_obs})",
        )

    def test_validation_errors(self) -> None:
        a = np.ones(5)
        with pytest.raises(ValueError, match="1-D arrays"):
            diebold_mariano_test(np.ones((2, 2)), np.ones((2, 2)))
        with pytest.raises(ValueError, match="at least 2"):
            diebold_mariano_test([1.0], [2.0])
        with pytest.raises(ValueError, match="finite"):
            diebold_mariano_test([1.0, np.nan, 3.0], [1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="horizon must be"):
            diebold_mariano_test(a, a, horizon=0)
        with pytest.raises(ValueError, match="horizon must be"):
            diebold_mariano_test(a, a, horizon=5)
        with pytest.raises(ValueError, match="horizon must be"):
            diebold_mariano_test(a, a, horizon=True)
        with pytest.raises(ValueError, match="variance_estimator"):
            diebold_mariano_test(a, a, variance_estimator="unknown")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="alpha"):
            diebold_mariano_test(a, a, alpha=1.0)
        with pytest.raises(ValueError, match="Unsupported alternative"):
            diebold_mariano_test(a, a, alternative="bad")  # type: ignore[arg-type]
