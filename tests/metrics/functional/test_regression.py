"""Tests for calibrax.metrics.functional.regression module."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing import TraceCounter
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics.functional.regression import (
    charbonnier_loss,
    crps,
    explained_variance,
    h1_error,
    huber_loss,
    log_cosh_loss,
    mae,
    mape,
    max_error,
    mean_error,
    mse,
    per_sample_h1_error,
    per_sample_relative_h1,
    per_sample_relative_l2,
    quantile_loss,
    r_squared,
    r_squared_adjusted,
    relative_error,
    relative_h1_error,
    relative_l2_error,
    rmse,
    smape,
)


class TestMSE:
    """Tests for mean squared error."""

    def test_perfect_predictions(self) -> None:
        """MSE should be 0 for identical arrays."""
        targets = jnp.array([1.0, 2.0, 3.0])
        assert mse(targets, targets) == pytest.approx(0.0, abs=1e-7)

    def test_known_value(self) -> None:
        """MSE should match hand-calculated value."""
        predictions = jnp.array([1.0, 2.0, 3.0])
        targets = jnp.array([1.0, 3.0, 5.0])
        # (0 + 1 + 4) / 3 = 5/3
        assert mse(predictions, targets) == pytest.approx(5.0 / 3.0, rel=1e-5)

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array, not a Python float."""
        result = mse(jnp.ones(3), jnp.zeros(3))
        assert isinstance(result, jax.Array)


class TestMAE:
    """Tests for mean absolute error."""

    def test_perfect_predictions(self) -> None:
        """MAE should be 0 for identical arrays."""
        targets = jnp.array([1.0, 2.0, 3.0])
        assert mae(targets, targets) == pytest.approx(0.0, abs=1e-7)

    def test_known_value(self) -> None:
        """MAE should match hand-calculated value."""
        predictions = jnp.array([1.0, 2.0, 3.0])
        targets = jnp.array([2.0, 4.0, 6.0])
        # (1 + 2 + 3) / 3 = 2.0
        assert mae(predictions, targets) == pytest.approx(2.0, rel=1e-5)


class TestRMSE:
    """Tests for root mean squared error."""

    def test_perfect_predictions(self) -> None:
        """RMSE should be 0 for identical arrays."""
        targets = jnp.array([1.0, 2.0, 3.0])
        assert rmse(targets, targets) == pytest.approx(0.0, abs=1e-7)

    def test_known_value(self) -> None:
        """RMSE should be sqrt of MSE."""
        predictions = jnp.array([1.0, 2.0, 3.0])
        targets = jnp.array([1.0, 3.0, 5.0])
        expected = (5.0 / 3.0) ** 0.5
        assert rmse(predictions, targets) == pytest.approx(expected, rel=1e-5)

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array, not a Python float."""
        result = rmse(jnp.ones(3), jnp.zeros(3))
        assert isinstance(result, jax.Array)

    def test_axis_gives_one_root_per_remaining_index(self) -> None:
        predictions = jnp.array([[0.0, 0.0], [3.0, 4.0]])
        targets = jnp.zeros((2, 2))
        # Row roots: sqrt(0) = 0 and sqrt((9 + 16) / 2).
        per_row = rmse(predictions, targets, axis=-1, reduction="none")
        assert per_row.tolist() == pytest.approx([0.0, (12.5) ** 0.5])
        assert float(rmse(predictions, targets, axis=-1)) == pytest.approx((12.5**0.5) / 2)
        assert float(rmse(predictions, targets, axis=-1, reduction="sum")) == pytest.approx(
            12.5**0.5
        )

    def test_without_an_axis_every_reduction_returns_the_one_root(self) -> None:
        predictions = jnp.array([1.0, 2.0, 3.0])
        targets = jnp.array([1.0, 3.0, 5.0])
        for reduction in ("none", "mean", "sum"):
            assert float(rmse(predictions, targets, reduction=reduction)) == pytest.approx(
                (5.0 / 3.0) ** 0.5, rel=1e-6
            )

    def test_mask_excludes_elements_before_the_root(self) -> None:
        predictions = jnp.array([2.0, 100.0, 4.0])
        targets = jnp.array([0.0, 0.0, 0.0])
        mask = jnp.array([True, False, True])
        # sqrt((4 + 16) / 2)
        assert float(rmse(predictions, targets, mask=mask)) == pytest.approx(10.0**0.5)

    def test_weights_give_the_weighted_mean_under_the_root(self) -> None:
        predictions = jnp.array([1.0, 3.0])
        targets = jnp.zeros(2)
        weights = jnp.array([3.0, 1.0])
        # sqrt((3 * 1 + 1 * 9) / 4) = sqrt(3)
        assert float(rmse(predictions, targets, weights=weights)) == pytest.approx(3.0**0.5)

    def test_batch_sum_is_refused(self) -> None:
        with pytest.raises(ValueError, match="batch_sum"):
            rmse(jnp.ones((2, 3)), jnp.zeros((2, 3)), reduction="batch_sum")

    def test_gradient_is_finite_at_a_perfect_prediction(self) -> None:
        targets = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        for axis in (None, -1):
            grad = jax.grad(lambda p, a=axis: rmse(p, targets, axis=a))(targets)
            assert bool(jnp.all(jnp.isfinite(grad)))
        away = jax.grad(lambda p: rmse(p, targets))(targets + 1.0)
        assert bool(jnp.all(jnp.isfinite(away)))
        assert float(jnp.abs(away).sum()) > 0.0

    def test_jit_traces_once_and_vmap_matches_the_axis_form(self) -> None:
        counter = TraceCounter()
        compiled = jax.jit(counter.wrap(rmse), static_argnames=("reduction", "axis"))
        predictions = jnp.arange(6.0).reshape(2, 3)
        targets = jnp.ones((2, 3))
        with counter.expect(new_traces=1):
            compiled(predictions, targets, axis=-1, reduction="none")
        with counter.expect(new_traces=0):
            compiled(predictions * 2.0, targets, axis=-1, reduction="none")
        batched = jax.vmap(rmse)(predictions, targets)
        assert batched.tolist() == pytest.approx(
            rmse(predictions, targets, axis=-1, reduction="none").tolist()
        )


class TestRSquared:
    """Tests for coefficient of determination."""

    def test_perfect_fit(self) -> None:
        """R-squared should be ~1.0 for perfect predictions."""
        targets = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert r_squared(targets, targets) == pytest.approx(1.0, abs=1e-5)

    def test_poor_fit(self) -> None:
        """R-squared should be low for poor predictions."""
        predictions = jnp.array([5.0, 4.0, 3.0, 2.0, 1.0])
        targets = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = r_squared(predictions, targets)
        assert result < 0.0  # Negative R^2 means worse than mean

    def test_mean_predictor(self) -> None:
        """Predicting the mean should give R-squared ~0."""
        targets = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        predictions = jnp.full_like(targets, jnp.mean(targets))
        assert r_squared(predictions, targets) == pytest.approx(0.0, abs=1e-5)


class TestRSquaredAdjusted:
    """Tests for r_squared_adjusted."""

    def test_known_value(self) -> None:
        predictions = jnp.array([1.1, 2.1, 2.9, 4.0])
        targets = jnp.array([1.0, 2.0, 3.0, 4.0])
        result = r_squared_adjusted(predictions, targets, num_predictors=1)
        assert result > 0.9

    def test_penalty_for_predictors(self) -> None:
        predictions = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        targets = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        r2_1 = r_squared_adjusted(predictions, targets, num_predictors=1)
        r2_3 = r_squared_adjusted(predictions, targets, num_predictors=3)
        # More predictors → lower adjusted R² (penalizes complexity)
        assert r2_1 >= r2_3 - 1e-5

    def test_returns_jax_scalar(self) -> None:
        predictions = jnp.array([1.0, 2.0])
        targets = jnp.array([1.0, 2.0])
        result = r_squared_adjusted(predictions, targets, num_predictors=1)
        assert isinstance(result, jax.Array)


class TestMAPE:
    """Tests for mean absolute percentage error."""

    def test_perfect_predictions(self) -> None:
        """MAPE should be ~0 for identical arrays."""
        targets = jnp.array([1.0, 2.0, 3.0])
        assert mape(targets, targets) == pytest.approx(0.0, abs=1e-5)

    def test_known_value(self) -> None:
        """MAPE should match hand-calculated value."""
        predictions = jnp.array([1.1, 2.2, 3.3])
        targets = jnp.array([1.0, 2.0, 3.0])
        # |0.1/1| + |0.2/2| + |0.3/3| = 0.1 + 0.1 + 0.1 => mean = 0.1
        assert mape(predictions, targets) == pytest.approx(0.1, rel=1e-3)

    def test_handles_near_zero_targets(self) -> None:
        """MAPE should not produce inf for near-zero targets."""
        predictions = jnp.array([0.1])
        targets = jnp.array([0.0])
        result = mape(predictions, targets)
        assert jnp.isfinite(result)


class TestRelativeError:
    """Tests for mean relative error."""

    def test_perfect_predictions(self) -> None:
        """Relative error should be ~0 for identical arrays."""
        targets = jnp.array([1.0, 2.0, 3.0])
        assert relative_error(targets, targets) == pytest.approx(0.0, abs=1e-5)

    def test_known_value(self) -> None:
        """Relative error should be L2 norm ratio."""
        predictions = jnp.array([2.0, 4.0])
        targets = jnp.array([1.0, 2.0])
        # diff = [1, 2], norm = sqrt(5)
        # target norm = sqrt(5)
        # relative = sqrt(5) / sqrt(5) = 1.0
        assert relative_error(predictions, targets) == pytest.approx(1.0, rel=1e-5)

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array, not a Python float."""
        result = relative_error(jnp.ones(3), jnp.ones(3) * 2)
        assert isinstance(result, jax.Array)


class TestExplainedVariance:
    """Tests for explained variance score."""

    def test_perfect_predictions(self) -> None:
        """Explained variance should be ~1.0 for perfect predictions."""
        targets = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert explained_variance(targets, targets) == pytest.approx(1.0, abs=1e-5)

    def test_mean_predictor(self) -> None:
        """Predicting the mean should give explained variance ~0."""
        targets = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        predictions = jnp.full_like(targets, jnp.mean(targets))
        assert explained_variance(predictions, targets) == pytest.approx(0.0, abs=1e-5)

    def test_constant_bias_invariance(self) -> None:
        """Explained variance should be invariant to constant bias."""
        targets = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        # Predictions = targets + constant offset
        predictions = targets + 10.0
        # Residuals have zero variance -> explained variance = 1.0
        assert explained_variance(predictions, targets) == pytest.approx(1.0, abs=1e-5)

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array, not a Python float."""
        result = explained_variance(jnp.ones(3), jnp.arange(3.0))
        assert isinstance(result, jax.Array)


class TestMaxError:
    """Tests for maximum absolute error."""

    def test_perfect_predictions(self) -> None:
        """Max error should be 0 for identical arrays."""
        targets = jnp.array([1.0, 2.0, 3.0])
        assert max_error(targets, targets) == pytest.approx(0.0, abs=1e-7)

    def test_known_value(self) -> None:
        """Max error should return the largest absolute difference."""
        predictions = jnp.array([1.0, 2.0, 3.0])
        targets = jnp.array([1.0, 3.0, 6.0])
        # Errors: |0|, |1|, |3| -> max = 3.0
        assert max_error(predictions, targets) == pytest.approx(3.0, rel=1e-5)

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array, not a Python float."""
        result = max_error(jnp.ones(3), jnp.zeros(3))
        assert isinstance(result, jax.Array)


class TestHuberLoss:
    """Tests for Huber loss."""

    def test_perfect_predictions(self) -> None:
        """Huber loss should be 0 for identical arrays."""
        targets = jnp.array([1.0, 2.0, 3.0])
        assert huber_loss(targets, targets) == pytest.approx(0.0, abs=1e-7)

    def test_small_errors_quadratic(self) -> None:
        """For small errors, Huber loss should equal 0.5 * MSE."""
        predictions = jnp.array([1.0, 2.0, 3.0])
        targets = jnp.array([1.1, 2.2, 3.3])
        # Errors within delta=1.0 -> quadratic regime
        expected_mse = mse(predictions, targets)
        assert huber_loss(predictions, targets) == pytest.approx(0.5 * expected_mse, rel=1e-5)

    def test_large_errors_linear(self) -> None:
        """For large errors, Huber loss should be linear in |error|."""
        predictions = jnp.array([0.0])
        targets = jnp.array([10.0])
        # |error| = 10 >> delta=1.0 -> linear: delta * (|e| - 0.5*delta) = 1*(10-0.5) = 9.5
        assert huber_loss(predictions, targets, delta=1.0) == pytest.approx(9.5, rel=1e-5)

    def test_custom_delta(self) -> None:
        """Custom delta should change the transition threshold."""
        predictions = jnp.array([0.0])
        targets = jnp.array([2.0])
        # delta=5.0: |error|=2 <= 5 -> quadratic: 0.5 * 4 = 2.0
        assert huber_loss(predictions, targets, delta=5.0) == pytest.approx(2.0, rel=1e-5)

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array, not a Python float."""
        result = huber_loss(jnp.ones(3), jnp.zeros(3))
        assert isinstance(result, jax.Array)


class TestQuantileLoss:
    """Tests for quantile (pinball) loss."""

    def test_perfect_predictions(self) -> None:
        """Quantile loss should be 0 for identical arrays."""
        targets = jnp.array([1.0, 2.0, 3.0])
        assert quantile_loss(targets, targets) == pytest.approx(0.0, abs=1e-7)

    def test_median_equals_half_mae(self) -> None:
        """At quantile=0.5, loss should equal 0.5 * MAE."""
        predictions = jnp.array([1.0, 2.0, 3.0])
        targets = jnp.array([2.0, 4.0, 6.0])
        expected_mae = mae(predictions, targets)
        assert quantile_loss(predictions, targets, quantile=0.5) == pytest.approx(
            0.5 * expected_mae, rel=1e-5
        )

    def test_asymmetric_penalty(self) -> None:
        """High quantile should penalize under-prediction more."""
        predictions = jnp.array([0.0])
        targets = jnp.array([1.0])
        # Under-prediction: diff = 1.0, q=0.9 -> 0.9 * 1.0 = 0.9
        assert quantile_loss(predictions, targets, quantile=0.9) == pytest.approx(0.9, rel=1e-5)
        # Over-prediction: diff = -1.0, q=0.9 -> (0.9 - 1.0) * (-1.0) = 0.1
        assert quantile_loss(targets, predictions, quantile=0.9) == pytest.approx(0.1, rel=1e-5)

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array, not a Python float."""
        result = quantile_loss(jnp.ones(3), jnp.zeros(3))
        assert isinstance(result, jax.Array)


class TestLogCoshLoss:
    """Tests for log-cosh loss."""

    def test_perfect_predictions(self) -> None:
        """Log-cosh loss should be 0 for identical arrays."""
        targets = jnp.array([1.0, 2.0, 3.0])
        assert log_cosh_loss(targets, targets) == pytest.approx(0.0, abs=1e-7)

    def test_small_errors_approx_half_mse(self) -> None:
        """For small errors, log-cosh ≈ 0.5 * error^2 (MSE-like)."""
        predictions = jnp.array([1.0, 2.0, 3.0])
        targets = jnp.array([1.01, 2.01, 3.01])
        result = log_cosh_loss(predictions, targets)
        expected_half_mse = 0.5 * mse(predictions, targets)
        assert result == pytest.approx(expected_half_mse, rel=1e-2)

    def test_always_non_negative(self) -> None:
        """Log-cosh loss should always be >= 0."""
        predictions = jnp.array([-5.0, 0.0, 5.0])
        targets = jnp.array([5.0, 0.0, -5.0])
        assert log_cosh_loss(predictions, targets) >= 0.0

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array, not a Python float."""
        result = log_cosh_loss(jnp.ones(3), jnp.zeros(3))
        assert isinstance(result, jax.Array)


class TestSMAPE:
    """Tests for symmetric mean absolute percentage error."""

    def test_perfect_predictions(self) -> None:
        """SMAPE should be ~0 for identical arrays."""
        targets = jnp.array([1.0, 2.0, 3.0])
        assert smape(targets, targets) == pytest.approx(0.0, abs=1e-5)

    def test_symmetry(self) -> None:
        """SMAPE(p, t) should equal SMAPE(t, p)."""
        predictions = jnp.array([1.0, 2.0, 3.0])
        targets = jnp.array([2.0, 4.0, 6.0])
        assert smape(predictions, targets) == pytest.approx(smape(targets, predictions), rel=1e-5)

    def test_known_value(self) -> None:
        """SMAPE should match hand-calculated value."""
        predictions = jnp.array([2.0])
        targets = jnp.array([1.0])
        # |2-1| / ((|2|+|1|)/2) = 1 / 1.5 = 2/3
        assert smape(predictions, targets) == pytest.approx(2.0 / 3.0, rel=1e-4)

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array, not a Python float."""
        result = smape(jnp.ones(3), jnp.ones(3) * 2)
        assert isinstance(result, jax.Array)


class TestCRPS:
    """Tests for empirical continuous ranked probability score."""

    def test_known_ensemble_value(self) -> None:
        """CRPS should match a hand-calculated ensemble value."""
        predictions = jnp.array([[0.0, 1.0, 2.0]])
        targets = jnp.array([1.0])
        assert crps(predictions, targets) == pytest.approx(2.0 / 9.0, rel=1e-6)

    def test_exact_ensemble_is_lower_than_spread_ensemble(self) -> None:
        """Exact ensembles should score better than spread ensembles."""
        exact = crps(jnp.array([[1.0, 1.0, 1.0]]), jnp.array([1.0]))
        spread = crps(jnp.array([[0.0, 1.0, 2.0]]), jnp.array([1.0]))
        assert exact < spread

    def test_one_dimensional_predictions_raise(self) -> None:
        """CRPS requires an explicit ensemble-member dimension."""
        with pytest.raises(ValueError, match="2-dimensional"):
            crps(jnp.array([0.0, 1.0, 2.0]), jnp.array([1.0, 1.0, 1.0]))

    def test_single_member_ensemble_raises(self) -> None:
        """CRPS requires at least two ensemble members."""
        with pytest.raises(ValueError, match="at least two ensemble members"):
            crps(jnp.array([[1.0], [2.0]]), jnp.array([1.0, 2.0]))

    def test_sample_count_mismatch_raises(self) -> None:
        """Prediction and target sample counts must match."""
        with pytest.raises(ValueError, match="matching sample count"):
            crps(jnp.ones((2, 3)), jnp.ones(3))

    def test_scalar_target_for_single_sample(self) -> None:
        """A scalar target is accepted for a single ensemble forecast."""
        predictions = jnp.array([[0.0, 1.0, 2.0]])
        assert crps(predictions, jnp.array(1.0)) == pytest.approx(2.0 / 9.0, rel=1e-6)

    def test_returns_jax_scalar_under_jit(self) -> None:
        """JIT-compiled CRPS should return a JAX scalar array."""
        result = jax.jit(crps)(jnp.array([[0.0, 1.0, 2.0]]), jnp.array([1.0]))
        assert isinstance(result, jax.Array)
        assert result == pytest.approx(2.0 / 9.0, rel=1e-6)


class TestShapeValidation:
    """Tests for input shape validation."""

    def test_shape_mismatch_raises(self) -> None:
        """Mismatched shapes should raise ValueError."""
        with pytest.raises(ValueError, match="Shape mismatch"):
            mse(jnp.ones(3), jnp.ones(4))

    def test_2d_arrays_work(self) -> None:
        """Functions should work with multi-dimensional arrays."""
        predictions = jnp.ones((2, 3))
        targets = jnp.zeros((2, 3))
        result = mse(predictions, targets)
        assert result == pytest.approx(1.0)

    def test_scalar_inputs_work(self) -> None:
        """Functions should work with scalar inputs."""
        result = mse(jnp.array(1.0), jnp.array(2.0))
        assert result == pytest.approx(1.0)


class TestRelativeL2Error:
    """The per-sample relative L2 of operator learning (PDEBench convention)."""

    def test_per_sample_ratios(self) -> None:
        target = jnp.array([[3.0, 4.0], [6.0, 8.0]])  # norms 5 and 10
        per_sample = per_sample_relative_l2(jnp.zeros((2, 2)), target)
        assert per_sample.shape == (2,)
        assert bool(jnp.allclose(per_sample, 1.0, atol=1e-4))
        assert relative_l2_error(jnp.zeros((2, 2)), target) == pytest.approx(1.0, rel=1e-4)

    def test_identical_fields_have_zero_error(self) -> None:
        field = jnp.arange(12.0).reshape(3, 4)
        assert relative_l2_error(field, field) == pytest.approx(0.0, abs=1e-6)

    def test_flattens_trailing_axes_per_sample(self) -> None:
        target = jnp.ones((4, 8, 8, 1))
        assert relative_l2_error(target * 1.1, target) == pytest.approx(0.1, rel=1e-3)

    def test_tiny_target_and_zero_target_across_all_three_relative_l2_functions(self) -> None:
        """Tiny float32 targets give exact ratios without underflow; zero targets return NaN."""
        pred = jnp.ones((1, 64), dtype=jnp.float32)

        for scale in (1e-3, 1e-20, 1e-25):
            target = jnp.full((1, 64), scale, dtype=jnp.float32)
            with jax.enable_x64(True):
                p64 = jnp.asarray(np.asarray(pred), dtype=jnp.float64)
                t64 = jnp.asarray(np.asarray(target), dtype=jnp.float64)

                def ref64(p: jax.Array, t: jax.Array) -> jax.Array:
                    return jnp.linalg.norm(p - t) / jnp.linalg.norm(t)

                expected = np.asarray(ref64(p64, t64), dtype=np.float64)
                cond = float(mixed_condition_number(ref64, p64, t64))

            assert_forward_error(
                per_sample_relative_l2(pred, target)[0],
                expected,
                condition=cond,
                what=f"per_sample_relative_l2 at target={scale}",
            )
            assert_forward_error(
                relative_l2_error(pred, target),
                expected,
                condition=cond,
                what=f"relative_l2_error at target={scale}",
            )
            assert_forward_error(
                relative_error(pred, target),
                expected,
                condition=cond,
                what=f"relative_error at target={scale}",
            )

        zero_target = jnp.zeros((1, 64), dtype=jnp.float32)
        assert bool(jnp.isnan(per_sample_relative_l2(pred, zero_target)[0]))
        assert bool(jnp.isnan(relative_l2_error(pred, zero_target)))
        assert bool(jnp.isnan(relative_error(pred, zero_target)))

    def test_power_of_two_scale_invariance_from_2_neg100_to_2_pos100(self) -> None:
        """Scaling both inputs by any power of two in [2^-100, 2^100] leaves the ratio unchanged."""
        rng = np.random.default_rng(157)
        base_pred = jnp.asarray(rng.standard_normal((4, 16)), dtype=jnp.float32)
        base_target = jnp.asarray(rng.standard_normal((4, 16)), dtype=jnp.float32)

        ref_ps = np.asarray(per_sample_relative_l2(base_pred, base_target))
        ref_l2 = np.asarray(relative_l2_error(base_pred, base_target))
        ref_err = np.asarray(relative_error(base_pred, base_target))

        for exp in (-100, -50, 50, 100):
            factor = jnp.asarray(2.0**exp, dtype=jnp.float32)
            p_s = base_pred * factor
            t_s = base_target * factor
            np.testing.assert_array_equal(np.asarray(per_sample_relative_l2(p_s, t_s)), ref_ps)
            np.testing.assert_array_equal(np.asarray(relative_l2_error(p_s, t_s)), ref_l2)
            np.testing.assert_array_equal(np.asarray(relative_error(p_s, t_s)), ref_err)

    def test_jit_grad_vmap_and_finite_zero_target_gradient(self) -> None:
        pred, target = jnp.full((6, 5), 0.5, dtype=jnp.float32), jnp.ones((6, 5), dtype=jnp.float32)
        assert bool(jnp.isfinite(jax.jit(relative_l2_error)(pred, target)))
        assert bool(jnp.all(jnp.isfinite(jax.grad(relative_l2_error)(pred, target))))
        assert bool(jnp.isfinite(jax.jit(relative_error)(pred, target)))
        assert bool(jnp.all(jnp.isfinite(jax.grad(relative_error)(pred, target))))
        assert jax.vmap(per_sample_relative_l2)(pred[None], target[None]).shape == (1, 6)

        def _scan_step(
            acc: jax.Array, pair: tuple[jax.Array, jax.Array]
        ) -> tuple[jax.Array, jax.Array]:
            val = relative_l2_error(pair[0], pair[1])
            return acc + val, val

        scan_total, scan_vals = jax.lax.scan(
            _scan_step,
            jnp.float32(0.0),
            (jnp.stack([pred, pred, pred]), jnp.stack([target, target, target])),
        )
        assert scan_vals.shape == (3,)
        assert float(scan_total) == 1.5

        # Zero-target case: primal is NaN, gradients with respect to both arguments are finite (0).
        zero_target = jnp.zeros((2, 4), dtype=jnp.float32)
        ones_pred = jnp.ones((2, 4), dtype=jnp.float32)
        for fn in (relative_l2_error, relative_error):
            grad_p, grad_t = jax.grad(fn, argnums=(0, 1))(ones_pred, zero_target)
            assert bool(jnp.all(jnp.isfinite(grad_p)))
            assert bool(jnp.all(jnp.isfinite(grad_t)))
            assert float(jnp.max(jnp.abs(grad_p))) == 0.0
            assert float(jnp.max(jnp.abs(grad_t))) == 0.0

    def test_masked_zero_target_is_excluded_while_active_zero_target_is_nan(self) -> None:
        pred = jnp.array([[2.0, 2.0], [3.0, 4.0], [1.0, 1.0]], dtype=jnp.float32)
        target = jnp.array([[1.0, 1.0], [0.0, 0.0], [2.0, 2.0]], dtype=jnp.float32)
        keep_excluding_zero = jnp.array([True, False, True])
        keep_including_zero = jnp.array([True, True, False])

        masked_val = relative_l2_error(pred, target, mask=keep_excluding_zero)
        subset_val = relative_l2_error(pred[keep_excluding_zero], target[keep_excluding_zero])
        assert float(masked_val) == pytest.approx(float(subset_val), rel=1e-6)
        grad_masked = jax.grad(lambda p: relative_l2_error(p, target, mask=keep_excluding_zero))(
            pred
        )
        assert bool(jnp.all(jnp.isfinite(grad_masked)))
        assert float(jnp.max(jnp.abs(grad_masked[1]))) == 0.0

        assert bool(jnp.isnan(relative_l2_error(pred, target, mask=keep_including_zero)))

    def test_overflow_regime_and_extreme_scale_gaps_match_float64(self) -> None:
        """Near-max inputs and 2^121 / 2^-120 scale gaps stay finite and match float64."""
        fmax = np.float32(np.finfo(np.float32).max)
        cases = [
            (
                "0.9max_vs_0.45max",
                jnp.full((1, 8), np.float32(0.9) * fmax, dtype=jnp.float32),
                jnp.full((1, 8), np.float32(0.45) * fmax, dtype=jnp.float32),
            ),
            (
                "0.9max_vs_-0.9max",
                jnp.full((1, 8), np.float32(0.9) * fmax, dtype=jnp.float32),
                jnp.full((1, 8), np.float32(-0.9) * fmax, dtype=jnp.float32),
            ),
            (
                "gap_2_pos121",
                jnp.full((1, 8), np.float32(2.0**61), dtype=jnp.float32),
                jnp.full((1, 8), np.float32(2.0**-60), dtype=jnp.float32),
            ),
            (
                "gap_2_neg120",
                jnp.array([[np.float32(2.0**60), np.float32(0.0)]], dtype=jnp.float32),
                jnp.array(
                    [[np.float32(2.0**60), np.float32(2.0**-60)]],
                    dtype=jnp.float32,
                ),
            ),
        ]

        for label, pred, target in cases:
            with jax.enable_x64(True):
                p64 = jnp.asarray(np.asarray(pred, dtype=np.float64), dtype=jnp.float64)
                t64 = jnp.asarray(np.asarray(target, dtype=np.float64), dtype=jnp.float64)

                def _ref64(p: jax.Array, t: jax.Array) -> jax.Array:
                    return jnp.linalg.norm(p - t) / jnp.linalg.norm(t)

                expected = _ref64(p64, t64)
                cond = float(mixed_condition_number(_ref64, p64, t64))

            assert_forward_error(
                per_sample_relative_l2(pred, target)[0],
                expected,
                condition=cond,
                what=f"per_sample_relative_l2 {label}",
            )
            assert_forward_error(
                relative_l2_error(pred, target),
                expected,
                condition=cond,
                what=f"relative_l2_error {label}",
            )
            assert_forward_error(
                relative_error(pred, target),
                expected,
                condition=cond,
                what=f"relative_error {label}",
            )

    def test_composed_ratio_gradients_match_float64_and_stay_finite_near_max(self) -> None:
        """Composed ratio gradients match float64 under wide scale separation and stay finite near max."""
        rng = np.random.default_rng(192)
        base_p = rng.standard_normal((2, 8)).astype(np.float32) + np.float32(2.0)
        base_t = rng.standard_normal((2, 8)).astype(np.float32) + np.float32(3.0)

        grad_cases = [
            (
                "unit_scale",
                jnp.asarray(base_p, dtype=jnp.float32),
                jnp.asarray(base_t, dtype=jnp.float32),
            ),
            (
                "both_huge_2_pos40",
                jnp.asarray(base_p * np.float32(2.0**40), dtype=jnp.float32),
                jnp.asarray(base_t * np.float32(2.0**40), dtype=jnp.float32),
            ),
            (
                "both_tiny_2_neg40",
                jnp.asarray(base_p * np.float32(2.0**-40), dtype=jnp.float32),
                jnp.asarray(base_t * np.float32(2.0**-40), dtype=jnp.float32),
            ),
            (
                "wide_large_over_small",
                jnp.asarray(base_p * np.float32(2.0**20), dtype=jnp.float32),
                jnp.asarray(base_t * np.float32(2.0**-20), dtype=jnp.float32),
            ),
            (
                "coord_sep_small_over_large",
                jnp.array([[2.0**20, 2.0**-20], [2.0**20, -(2.0**-19)]], dtype=jnp.float32),
                jnp.array([[2.0**20, 0.0], [2.0**20, 0.0]], dtype=jnp.float32),
            ),
        ]
        for label, pred, target in grad_cases:
            with jax.enable_x64(True):
                p64 = jnp.asarray(np.asarray(pred, dtype=np.float64), dtype=jnp.float64)
                t64 = jnp.asarray(np.asarray(target, dtype=np.float64), dtype=jnp.float64)

                def _ref_err_grad(p: jax.Array, t: jax.Array) -> tuple[jax.Array, jax.Array]:
                    return jax.grad(
                        lambda x, y: jnp.linalg.norm(x - y) / jnp.linalg.norm(y),
                        argnums=(0, 1),
                    )(p, t)

                def _ref_l2_grad(p: jax.Array, t: jax.Array) -> tuple[jax.Array, jax.Array]:
                    return jax.grad(
                        lambda x, y: jnp.mean(
                            jnp.linalg.norm(x - y, axis=1) / jnp.linalg.norm(y, axis=1)
                        ),
                        argnums=(0, 1),
                    )(p, t)

                exp_err_p, exp_err_t = _ref_err_grad(p64, t64)
                cond_err_p, cond_err_t = mixed_condition_number(_ref_err_grad, p64, t64)
                exp_l2_p, exp_l2_t = _ref_l2_grad(p64, t64)
                cond_l2_p, cond_l2_t = mixed_condition_number(_ref_l2_grad, p64, t64)

            got_err_p, got_err_t = jax.grad(relative_error, argnums=(0, 1))(pred, target)
            got_l2_p, got_l2_t = jax.grad(relative_l2_error, argnums=(0, 1))(pred, target)
            assert_forward_error(
                got_err_p,
                exp_err_p,
                condition=float(cond_err_p),
                what=f"grad_p(relative_error) {label}",
            )
            assert_forward_error(
                got_err_t,
                exp_err_t,
                condition=float(cond_err_t),
                what=f"grad_t(relative_error) {label}",
            )
            assert_forward_error(
                got_l2_p,
                exp_l2_p,
                condition=float(cond_l2_p),
                what=f"grad_p(relative_l2_error) {label}",
            )
            assert_forward_error(
                got_l2_t,
                exp_l2_t,
                condition=float(cond_l2_t),
                what=f"grad_t(relative_l2_error) {label}",
            )

        fmax = np.float32(np.finfo(np.float32).max)
        for p_mul, t_mul in [(0.9, 0.45), (0.9, -0.9)]:
            pred = jnp.full((1, 8), np.float32(p_mul) * fmax, dtype=jnp.float32)
            target = jnp.full((1, 8), np.float32(t_mul) * fmax, dtype=jnp.float32)
            for fn in (relative_error, relative_l2_error):
                gp, gt = jax.grad(fn, argnums=(0, 1))(pred, target)
                assert bool(jnp.all(jnp.isfinite(gp)))
                assert bool(jnp.all(jnp.isfinite(gt)))


class TestMaskedWeightedReduction:
    """The losses take a mask, weights, a reduction and an axis, and agree with hand computations."""

    predictions = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [1.0, 1.0, 1.0]])
    targets = jnp.array([[1.0, 1.0, 1.0], [4.0, 4.0, 4.0], [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]])
    row_mask = jnp.array([True, True, False, True])

    def test_masked_mean_equals_the_mean_over_valid_rows(self) -> None:
        masked = mse(self.predictions, self.targets, mask=self.row_mask[:, None])
        valid = mse(self.predictions[self.row_mask], self.targets[self.row_mask])
        assert jnp.allclose(masked, valid)

    def test_weights_match_a_hand_computation(self) -> None:
        weights = jnp.array([1.0, 2.0, 0.5, 4.0])[:, None]
        squared = (self.predictions - self.targets) ** 2
        expected = jnp.sum(weights * squared) / jnp.sum(jnp.broadcast_to(weights, squared.shape))
        assert jnp.allclose(mse(self.predictions, self.targets, weights=weights), expected)

    def test_an_all_false_mask_gives_zero(self) -> None:
        """One documented result, finite, so a caller can check it at the host boundary."""
        nothing = jnp.zeros_like(self.predictions, dtype=bool)
        for loss in (mse, mae, huber_loss):
            value = loss(self.predictions, self.targets, mask=nothing)
            assert jnp.isfinite(value)
            assert value == 0.0

    def test_reductions_and_axis(self) -> None:
        squared = (self.predictions - self.targets) ** 2
        assert jnp.allclose(mse(self.predictions, self.targets, reduction="none"), squared)
        assert jnp.allclose(mse(self.predictions, self.targets, reduction="sum"), jnp.sum(squared))
        assert jnp.allclose(mse(self.predictions, self.targets, axis=0), jnp.mean(squared, axis=0))
        masked_none = mse(
            self.predictions, self.targets, mask=self.row_mask[:, None], reduction="none"
        )
        assert jnp.all(masked_none[2] == 0.0)

    def test_rejects_an_unknown_reduction(self) -> None:
        with pytest.raises(ValueError, match="reduction"):
            mse(self.predictions, self.targets, reduction="median")

    def test_jit_and_grad_work_through_the_mask(self) -> None:
        mask = self.row_mask[:, None]

        def loss(p: jax.Array) -> jax.Array:
            return mae(p, self.targets, mask=mask)

        eager = loss(self.predictions)
        assert jnp.allclose(jax.jit(loss)(self.predictions), eager)
        gradient = jax.grad(loss)(self.predictions)
        assert jnp.all(jnp.isfinite(gradient))
        assert jnp.all(gradient[2] == 0.0)

    def test_huber_and_relative_l2_take_the_same_keywords(self) -> None:
        huber_masked = huber_loss(self.predictions, self.targets, mask=self.row_mask[:, None])
        huber_valid = huber_loss(self.predictions[self.row_mask], self.targets[self.row_mask])
        assert jnp.allclose(huber_masked, huber_valid)
        per_sample_weights = jnp.array([1.0, 1.0, 0.0, 1.0])
        weighted = relative_l2_error(self.predictions, self.targets, weights=per_sample_weights)
        unweighted = relative_l2_error(self.predictions[self.row_mask], self.targets[self.row_mask])
        assert jnp.allclose(weighted, unweighted)


class TestCharbonnierLoss:
    """Charbonnier loss, ``(e^2 + eps^2)^(alpha/2)``, a differentiable L1."""

    def test_perfect_predictions_give_epsilon(self) -> None:
        x = jnp.array([1.0, 2.0, 3.0])
        assert jnp.allclose(charbonnier_loss(x, x, epsilon=1e-3), 1e-3)

    def test_known_value(self) -> None:
        predictions = jnp.array([1.0, 2.0, 3.0])
        targets = jnp.array([0.0, 0.0, 0.0])
        expected = jnp.mean(jnp.sqrt(predictions**2 + 1e-3**2))
        assert jnp.allclose(charbonnier_loss(predictions, targets), expected)

    def test_alpha_and_reduction(self) -> None:
        predictions = jnp.array([[3.0, 0.0], [0.0, 4.0]])
        targets = jnp.zeros_like(predictions)
        elementwise = charbonnier_loss(
            predictions, targets, epsilon=0.0, alpha=2.0, reduction="none"
        )
        assert jnp.allclose(elementwise, predictions**2)
        assert jnp.allclose(
            charbonnier_loss(predictions, targets, epsilon=0.0, reduction="sum"), 7.0
        )

    def test_is_differentiable_at_zero_error(self) -> None:
        x = jnp.array([0.0, 0.0])
        gradient = jax.grad(lambda p: charbonnier_loss(p, x))(x)
        assert jnp.all(jnp.isfinite(gradient))


class TestMeanError:
    """Signed prediction bias ``E[predictions - targets]``."""

    def test_signed_bias_and_antisymmetry(self) -> None:
        predictions = jnp.array([2.5, 4.0, 5.5], dtype=jnp.float32)
        targets = jnp.array([1.0, 4.0, 6.0], dtype=jnp.float32)
        # (1.5 + 0.0 - 0.5) / 3 = 1/3
        val = mean_error(predictions, targets)
        assert isinstance(val, jax.Array)
        assert float(val) == pytest.approx(1.0 / 3.0, abs=1e-7)
        assert float(mean_error(targets, predictions)) == pytest.approx(-1.0 / 3.0, abs=1e-7)
        assert float(mean_error(targets, targets)) == 0.0

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="Shape mismatch"):
            mean_error(jnp.ones(3), jnp.ones(4))

    def test_empty_selection_returns_nan(self) -> None:
        empty = jnp.zeros(0, dtype=jnp.float32)
        assert np.isnan(float(mean_error(empty, empty)))

        p = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
        t = jnp.array([0.5, 1.5, 2.5], dtype=jnp.float32)
        no_keep = jnp.zeros_like(p, dtype=bool)
        zero_weights = jnp.zeros_like(p)
        assert np.isnan(float(mean_error(p, t, mask=no_keep)))
        assert np.isnan(float(mean_error(p, t, weights=zero_weights)))

    def test_masked_non_finite_excluded_from_value_and_gradients(self) -> None:
        p = jnp.array([float("nan"), 3.0, 5.0], dtype=jnp.float32)
        t = jnp.array([1.0, 1.0, 2.0], dtype=jnp.float32)
        keep = jnp.array([False, True, True])
        weights = jnp.array([2.0, 1.0, 3.0], dtype=jnp.float32)

        # (1 * (3 - 1) + 3 * (5 - 2)) / (1 + 3) = 11 / 4 = 2.75
        val = mean_error(p, t, mask=keep, weights=weights)
        assert float(val) == pytest.approx(2.75, abs=1e-7)

        grad_p = jax.grad(lambda x: mean_error(x, t, mask=keep, weights=weights))(p)
        assert bool(jnp.all(jnp.isfinite(grad_p)))
        np.testing.assert_allclose(np.asarray(grad_p), np.array([0.0, 0.25, 0.75]), atol=1e-7)

        grad_w = jax.grad(lambda w: mean_error(p, t, mask=keep, weights=w))(weights)
        assert bool(jnp.all(jnp.isfinite(grad_w)))
        assert float(grad_w[0]) == 0.0

    def test_zero_weight_preserves_finite_influence_and_drops_nan(self) -> None:
        p = jnp.array([4.0, 2.0, 1.0], dtype=jnp.float32)
        t = jnp.zeros(3, dtype=jnp.float32)
        w = jnp.array([0.0, 1.0, 3.0], dtype=jnp.float32)
        # Weighted mean is (0*4 + 1*2 + 3*1) / 4 = 5/4 = 1.25.
        # d/dw_0 at w_0=0 is (diff_0 * S - sum(w * diff)) / S^2 = (4*4 - 5) / 16 = 11/16.
        grad_w = jax.grad(lambda weights: mean_error(p, t, weights=weights))(w)
        assert float(grad_w[0]) == pytest.approx(11.0 / 16.0, abs=1e-7)

        p_nan = jnp.array([float("nan"), 2.0, 1.0], dtype=jnp.float32)
        assert float(mean_error(p_nan, t, weights=w)) == pytest.approx(1.25, abs=1e-7)
        grad_p_nan = jax.grad(lambda x: mean_error(x, t, weights=w))(p_nan)
        assert bool(jnp.all(jnp.isfinite(grad_p_nan)))

    def test_matches_numpy_average_within_summation_bound(self) -> None:
        rng = np.random.default_rng(42)
        n = 256
        p64 = rng.normal(loc=0.3, scale=2.0, size=n)
        t64 = rng.normal(loc=-0.1, scale=2.0, size=n)
        w64 = rng.uniform(0.1, 3.0, size=n)
        keep = rng.random(n) > 0.25

        p = jnp.asarray(p64, dtype=jnp.float32)
        t = jnp.asarray(t64, dtype=jnp.float32)
        w = jnp.asarray(w64, dtype=jnp.float32)
        m = jnp.asarray(keep)

        unit_roundoff = float(np.finfo(np.float32).eps) / 2.0
        k = n + 2
        gamma = k * unit_roundoff / (1.0 - k * unit_roundoff)

        diff32 = np.asarray(p, dtype=np.float64) - np.asarray(t, dtype=np.float64)
        w32 = np.where(keep, np.asarray(w, dtype=np.float64), 0.0)
        expected = float(np.average(diff32[keep], weights=w32[keep]))
        condition_scale = float(np.sum(w32 * np.abs(diff32)) / np.sum(w32))

        actual = float(mean_error(p, t, mask=m, weights=w))
        assert actual == pytest.approx(expected, abs=gamma * condition_scale)

    def test_jit_and_vmap_trace_once(self) -> None:
        counter = TraceCounter()
        compiled = jax.jit(counter.wrap(mean_error))
        p = jnp.arange(12.0, dtype=jnp.float32).reshape(3, 4)
        t = jnp.ones((3, 4), dtype=jnp.float32)
        with counter.expect(new_traces=1):
            compiled(p, t)
        with counter.expect(new_traces=0):
            compiled(p + 1.0, t)

        batched = jax.vmap(mean_error)(p, t)
        expected_rows = jnp.mean(p - t, axis=-1)
        np.testing.assert_allclose(np.asarray(batched), np.asarray(expected_rows), atol=1e-7)


class TestH1Error:
    """The H1 (Sobolev) error of a field and its gradient: Firedrake's norm, by quadrature.

    ``||e||_H1^2 = sum_q w_q (e_q^2 + |grad e_q|^2)``; the default weights are the uniform
    ``1 / Q``, the mean over the points of a domain of measure 1. Dyadic values keep the
    arithmetic exact, so most comparisons are equalities.
    """

    def test_identical_fields_and_gradients_have_zero_error(self) -> None:
        field = jnp.arange(8.0).reshape(2, 4) * 0.5
        grads = jnp.arange(16.0).reshape(2, 4, 2) * 0.25
        assert float(h1_error(field, field, grads, grads)) == 0.0
        assert float(relative_h1_error(field, field, grads, grads)) == 0.0

    def test_a_constant_offset_is_its_l2_norm(self) -> None:
        """e = c with equal gradients: the uniform-weight norm is |c|."""
        target = jnp.asarray([[1.0, 2.0, 3.0, 4.0]])
        grads = jnp.zeros((1, 4, 2))
        per_sample = per_sample_h1_error(target + 0.5, target, grads, grads)
        assert per_sample.shape == (1,)
        assert float(per_sample[0]) == 0.5

    def test_the_gradient_term_counts_every_component(self) -> None:
        """Equal values, gradients apart by (0.5, 0.5) at each point: sqrt(0.25 + 0.25)."""
        field = jnp.ones((1, 4))
        target_grads = jnp.zeros((1, 4, 2))
        assert float(h1_error(field, field, target_grads + 0.5, target_grads)) == pytest.approx(
            np.sqrt(0.5), rel=2 * np.finfo(np.float32).eps
        )

    def test_quadrature_weights_integrate(self) -> None:
        """Weights summing to 4 (a domain of measure 4) double the norm; the ratio is unchanged."""
        target = jnp.asarray([[1.0, 2.0, 3.0, 4.0]])
        grads = jnp.zeros((1, 4, 2))
        weights = jnp.ones(4)
        unit = h1_error(target + 0.5, target, grads, grads)
        scaled = h1_error(target + 0.5, target, grads, grads, quadrature_weights=weights)
        assert float(scaled) == 2.0 * float(unit)
        assert float(
            relative_h1_error(target + 0.5, target, grads, grads, quadrature_weights=weights)
        ) == float(relative_h1_error(target + 0.5, target, grads, grads))

    def test_the_relative_error_divides_by_the_targets_norm(self) -> None:
        """Target 1 with zero gradient has norm 1, so the relative error equals the absolute."""
        target = jnp.ones((1, 4))
        grads = jnp.zeros((1, 4, 2))
        rel = per_sample_relative_h1(target + 0.5, target, grads, grads)
        assert float(rel[0]) == 0.5

    def test_firedrakes_norm_of_a_known_function(self) -> None:
        """u = sin(pi x) sin(pi y) on the unit square has ||u||_H1^2 = 1/4 + pi^2/2.

        The midpoint rule on an N x N grid is second order, so the error is O(1/N^2); N = 400
        bounds it well below the 1e-4 relative tolerance used here (Firedrake's definition,
        ``firedrake/norms.py``: ``inner(v, v) + inner(grad(v), grad(v))``).
        """
        n = 400
        axis = (np.arange(n) + 0.5) / n
        x, y = np.meshgrid(axis, axis, indexing="ij")
        u = np.sin(np.pi * x) * np.sin(np.pi * y)
        grad = np.stack(
            [
                np.pi * np.cos(np.pi * x) * np.sin(np.pi * y),
                np.pi * np.sin(np.pi * x) * np.cos(np.pi * y),
            ],
            axis=-1,
        )
        with jax.enable_x64(True):
            got = h1_error(
                jnp.asarray(u.reshape(1, -1)),
                jnp.zeros((1, n * n)),
                jnp.asarray(grad.reshape(1, -1, 2)),
                jnp.zeros((1, n * n, 2)),
            )
        assert float(got) == pytest.approx(np.sqrt(0.25 + np.pi**2 / 2), rel=1e-4)

    def test_samples_flatten_and_reduce(self) -> None:
        """Each sample flattens its points; the default reduction is the mean over samples."""
        target = jnp.zeros((2, 2, 2))
        grads = jnp.zeros((2, 2, 2, 3))
        prediction = target.at[1].set(1.0)
        per_sample = per_sample_h1_error(prediction, target, grads, grads)
        assert per_sample.tolist() == [0.0, 1.0]
        assert float(h1_error(prediction, target, grads, grads)) == 0.5

    def test_a_zero_target_returns_nan_with_zero_gradient(self) -> None:
        zeros = jnp.zeros((1, 3))
        grads = jnp.zeros((1, 3, 2))
        pred = jnp.ones((1, 3))
        assert bool(jnp.isnan(relative_h1_error(pred, zeros, grads, grads)))
        g_pred = jax.grad(lambda p: relative_h1_error(p, zeros, grads, grads))(pred)
        assert bool(jnp.all(g_pred == 0.0))

    def test_mismatched_shapes_are_refused(self) -> None:
        field = jnp.zeros((1, 4))
        with pytest.raises(ValueError, match="Shape mismatch"):
            h1_error(field, jnp.zeros((1, 5)), jnp.zeros((1, 4, 2)), jnp.zeros((1, 4, 2)))
        with pytest.raises(ValueError, match="gradient"):
            h1_error(field, field, jnp.zeros((1, 3, 2)), jnp.zeros((1, 3, 2)))
        with pytest.raises(ValueError, match="gradient"):
            h1_error(field, field, jnp.zeros((1, 4, 2)), jnp.zeros((1, 4, 3)))
        with pytest.raises(ValueError, match="quadrature_weights"):
            h1_error(
                field,
                field,
                jnp.zeros((1, 4, 2)),
                jnp.zeros((1, 4, 2)),
                quadrature_weights=jnp.ones(3),
            )

    def test_jit_grad_vmap(self) -> None:
        target = jnp.ones((3, 5))
        grads = jnp.zeros((3, 5, 2))
        pred = jnp.full((3, 5), 0.5)
        value = jax.jit(relative_h1_error)(pred, target, grads, grads)
        assert float(value) == 0.5
        gradient = jax.grad(lambda p: h1_error(p, target, grads, grads))(target)
        assert bool(jnp.all(jnp.isfinite(gradient)))
        batched = jax.vmap(lambda p: h1_error(p, target, grads, grads))(jnp.stack([pred, target]))
        assert batched.tolist() == [0.5, 0.0]
