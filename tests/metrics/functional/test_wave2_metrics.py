"""Tests for RAE/MA-RAE, fold-error, Delta-AUPRC, risk-coverage, and censored metrics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from calibrax.metrics import MetricRegistry
from calibrax.metrics.functional import (
    area_under_risk_coverage,
    average_fold_error,
    delta_auprc,
    exceedance_calibration,
    excess_aurc,
    geometric_mean_fold_error,
    interval_violation_rate,
    macro_relative_absolute_error,
    relative_absolute_error,
    risk_coverage_curve,
    within_fold_fraction,
)


class TestRelativeAbsoluteErrorAndFoldMetrics:
    """Closed-form, masked, JIT, and gradient tests for RAE/MA-RAE and fold-error metrics."""

    def test_relative_absolute_error_closed_form_and_mask(self) -> None:
        targets = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
        preds = jnp.array([1.5, 2.0, 2.5, 4.0], dtype=jnp.float32)
        # sum(|p-t|) = 1.0, mean(t) = 2.5, sum(|t-2.5|) = 4.0 -> RAE = 0.25
        assert float(relative_absolute_error(preds, targets)) == pytest.approx(0.25, abs=1e-6)

        # Constant prediction equal to mean(t) has RAE == 1.0.
        assert float(
            relative_absolute_error(jnp.full_like(targets, 2.5), targets)
        ) == pytest.approx(1.0, abs=1e-6)

        # Masked entry with NaN does not poison result.
        preds_masked = jnp.array([1.5, 2.0, 2.5, 4.0, jnp.nan], dtype=jnp.float32)
        targets_masked = jnp.array([1.0, 2.0, 3.0, 4.0, jnp.nan], dtype=jnp.float32)
        mask = jnp.array([True, True, True, True, False])
        assert float(
            relative_absolute_error(preds_masked, targets_masked, mask=mask)
        ) == pytest.approx(0.25, abs=1e-6)

        # Constant targets -> NaN.
        assert np.isnan(float(relative_absolute_error(preds, jnp.ones(4))))

        # JIT and grad compatibility.
        jitted = jax.jit(relative_absolute_error)
        assert float(jitted(preds, targets)) == pytest.approx(0.25, abs=1e-6)
        grad = jax.grad(lambda p: relative_absolute_error(p, targets))(preds)
        assert bool(jnp.all(jnp.isfinite(grad)))
        assert bool(jnp.any(grad != 0.0))

    def test_macro_relative_absolute_error_partial_panel(self) -> None:
        targets = jnp.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]], dtype=jnp.float32)
        preds = jnp.array([[1.5, 10.0], [2.0, 20.0], [2.5, 30.0], [4.0, 40.0]], dtype=jnp.float32)
        # Task 0 RAE = 0.25, Task 1 RAE = 0.0 -> MA-RAE = 0.125
        assert float(macro_relative_absolute_error(preds, targets)) == pytest.approx(
            0.125, abs=1e-6
        )

        # Partially observed task panel with NaN outside mask.
        mask = jnp.array([[True, True], [True, True], [True, False], [True, True]], dtype=bool)
        targets_nan = targets.at[2, 1].set(jnp.nan)
        preds_nan = preds.at[2, 1].set(jnp.nan)
        assert float(
            macro_relative_absolute_error(preds_nan, targets_nan, mask=mask)
        ) == pytest.approx(0.125, abs=1e-6)

        # Non-2D rejected.
        with pytest.raises(ValueError, match="2D"):
            macro_relative_absolute_error(jnp.ones(4), jnp.ones(4))

    def test_fold_error_metrics_closed_form_and_guards(self) -> None:
        targets = jnp.array([1.0, 2.0, 4.0, 8.0], dtype=jnp.float32)
        preds = jnp.array([2.0, 1.0, 4.0, 16.0], dtype=jnp.float32)
        # Ratios: 2, 0.5, 1, 2 -> log10 ratios: +log10(2), -log10(2), 0, +log10(2)
        # AFE = 2^(1/4), GMFE = 2^(3/4), within 2-fold = 1.0, within 1.5-fold = 0.25
        assert float(average_fold_error(preds, targets)) == pytest.approx(2.0**0.25, rel=1e-6)
        assert float(geometric_mean_fold_error(preds, targets)) == pytest.approx(
            2.0**0.75, rel=1e-6
        )
        assert float(within_fold_fraction(preds, targets, fold=2.0)) == pytest.approx(1.0, abs=1e-6)
        assert float(within_fold_fraction(preds, targets, fold=1.5)) == pytest.approx(
            0.25, abs=1e-6
        )

        # Symmetry of GMFE and within_fold_fraction; reciprocal of AFE.
        assert float(geometric_mean_fold_error(targets, preds)) == pytest.approx(
            float(geometric_mean_fold_error(preds, targets)), rel=1e-6
        )
        assert float(average_fold_error(targets, preds)) == pytest.approx(
            1.0 / float(average_fold_error(preds, targets)), rel=1e-6
        )

        # Non-positive unmasked values -> NaN; masked non-positive ignored.
        bad_preds = preds.at[0].set(0.0)
        assert np.isnan(float(average_fold_error(bad_preds, targets)))
        assert np.isnan(float(geometric_mean_fold_error(bad_preds, targets)))
        assert np.isnan(float(within_fold_fraction(bad_preds, targets)))
        mask = jnp.array([False, True, True, True])
        assert np.isfinite(float(geometric_mean_fold_error(bad_preds, targets, mask=mask)))

        with pytest.raises(ValueError, match="fold"):
            within_fold_fraction(preds, targets, fold=0.5)


class TestDeltaAuprcAndRiskCoverage:
    """Tests for Delta AUPRC and tie-invariant risk-coverage metrics."""

    def test_delta_auprc_matches_average_precision_minus_base_rate(self) -> None:
        scores = jnp.array([0.9, 0.8, 0.2, 0.1], dtype=jnp.float32)
        labels = jnp.array([1, 1, 0, 0], dtype=jnp.int32)
        # Perfect separation: AP = 1.0, base_rate = 0.5 -> delta_auprc = 0.5
        assert float(delta_auprc(scores, labels)) == pytest.approx(0.5, abs=1e-6)
        # Constant tied scores -> AP == base_rate -> delta_auprc == 0.0
        assert float(delta_auprc(jnp.ones(4), labels)) == pytest.approx(0.0, abs=1e-6)
        # Degenerate single-class / empty / NaN -> NaN
        assert np.isnan(float(delta_auprc(scores, jnp.zeros(4, dtype=jnp.int32))))
        assert np.isnan(float(delta_auprc(scores, jnp.ones(4, dtype=jnp.int32))))
        assert np.isnan(float(delta_auprc(jnp.zeros(0), jnp.zeros(0))))
        assert np.isnan(float(delta_auprc(scores.at[0].set(jnp.nan), labels)))
        with pytest.raises(ValueError, match="1D shape"):
            delta_auprc(jnp.zeros((2, 2)), jnp.zeros((2, 2)))

    def test_risk_coverage_tie_invariance_and_oracle_zero_excess(self) -> None:
        errors = jnp.array([0.0, 1.0, 2.0, 3.0], dtype=jnp.float32)
        # Constant confidences -> every risk equals mean(errors) == 1.5 regardless of permutation
        cov, risks = risk_coverage_curve(jnp.ones(4), errors)
        np.testing.assert_allclose(cov, [0.25, 0.5, 0.75, 1.0], atol=1e-6)
        np.testing.assert_allclose(risks, [1.5, 1.5, 1.5, 1.5], atol=1e-6)
        assert float(area_under_risk_coverage(confidences=jnp.ones(4), errors=errors)) == (
            pytest.approx(1.5, abs=1e-6)
        )
        # Oracle confidence (-errors) yields excess_aurc == 0.0
        assert float(excess_aurc(confidences=-errors, errors=errors)) == pytest.approx(
            0.0, abs=1e-6
        )
        assert float(excess_aurc(confidences=errors, errors=errors)) > 0.0

        with pytest.raises(ValueError, match="1-D"):
            risk_coverage_curve(jnp.zeros((2, 2)), jnp.zeros((2, 2)))


class TestCensoredDecisionMetricsAndRegistry:
    """Tests for interval_violation_rate, exceedance_calibration, and registry entries."""

    def test_interval_violation_rate_evaluates_censored_rows_only(self) -> None:
        # Row 0: exact (ignored even though pred != y)
        # Row 1: right-censored [5, +inf), pred=4 -> VIOLATION
        # Row 2: right-censored [5, +inf), pred=6 -> OK
        # Row 3: left-censored (-inf, 2], pred=3 -> VIOLATION
        # Row 4: interval-censored [1, 4], pred=2 -> OK
        preds = jnp.array([99.0, 4.0, 6.0, 3.0, 2.0], dtype=jnp.float32)
        lower = jnp.array([1.0, 5.0, 5.0, -jnp.inf, 1.0], dtype=jnp.float32)
        upper = jnp.array([1.0, jnp.inf, jnp.inf, 2.0, 4.0], dtype=jnp.float32)
        assert float(interval_violation_rate(preds, lower, upper)) == pytest.approx(0.5, abs=1e-6)
        # All exact -> NaN (no censored rows)
        assert np.isnan(float(interval_violation_rate(preds[:1], lower[:1], upper[:1])))
        # Inverted bounds -> NaN
        assert np.isnan(
            float(interval_violation_rate(jnp.array([1.0]), jnp.array([5.0]), jnp.array([2.0])))
        )

    def test_exceedance_calibration_handles_resolvable_and_ambiguous_censored_rows(self) -> None:
        # Threshold t = 5.0:
        # Row 0: exact 6.0 -> truth = 1, p = 0.8
        # Row 1: exact 3.0 -> truth = 0, p = 0.2
        # Row 2: right-censored [5.5, +inf) -> truth = 1, p = 0.9
        # Row 3: left-censored (-inf, 4.5] -> truth = 0, p = 0.1
        # Row 4: right-censored [2.0, +inf) -> AMBIGUOUS (ignored even if p = 0.5)
        probs = jnp.array([0.8, 0.2, 0.9, 0.1, 0.5], dtype=jnp.float32)
        lower = jnp.array([6.0, 3.0, 5.5, -jnp.inf, 2.0], dtype=jnp.float32)
        upper = jnp.array([6.0, 3.0, jnp.inf, 4.5, jnp.inf], dtype=jnp.float32)
        # Resolvable pairs: (0.8, 1), (0.2, 0), (0.9, 1), (0.1, 0)
        # Each falls in its own bin -> |1-0.8|=0.2, |0-0.2|=0.2, |1-0.9|=0.1, |0-0.1|=0.1 -> mean = 0.15
        ece = exceedance_calibration(probs, lower, upper, threshold=5.0, num_bins=10)
        assert float(ece) == pytest.approx(0.15, abs=1e-6)
        assert float(
            jax.jit(lambda p: exceedance_calibration(p, lower, upper, threshold=5.0))(probs)
        ) == pytest.approx(0.15, abs=1e-6)
        # All ambiguous -> NaN
        assert np.isnan(
            float(
                exceedance_calibration(
                    jnp.array([0.5]), jnp.array([2.0]), jnp.array([jnp.inf]), threshold=5.0
                )
            )
        )

    def test_new_scalar_metrics_are_registered_and_conformal_fdr_removed(self) -> None:
        registry = MetricRegistry()
        for name in (
            "relative_absolute_error",
            "macro_relative_absolute_error",
            "average_fold_error",
            "geometric_mean_fold_error",
            "within_fold_fraction",
            "delta_auprc",
            "area_under_risk_coverage",
            "excess_aurc",
            "interval_violation_rate",
            "exceedance_calibration",
        ):
            assert registry.has(name), f"{name} missing from MetricRegistry"
        assert not registry.has("risk_coverage_curve")
        assert not registry.has("conformal_fdr_selection")
