"""Mask, weight, and reduction support on probabilistic forecast scoring rules.

Verifies weighted and masked evaluation for ``fair_crps``, ``energy_score``,
``spread_skill_ratio``, ``ranked_probability_score``,
``ensemble_ranked_probability_score``, and ``regression.crps`` against
independent NumPy float64 references, physical subsetting, excluded-NaN
gradient hygiene, zero-weight influence derivatives, empty-selection contracts,
and JAX transform composition (``jit``, ``grad``, ``vmap``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error

from calibrax.metrics.functional.forecasting import (
    energy_score,
    ensemble_ranked_probability_score,
    fair_crps,
    ranked_probability_score,
    spread_skill_ratio,
)
from calibrax.metrics.functional.regression import crps


def _ensemble_fixture() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    rng = np.random.default_rng(2026)
    pred = jnp.asarray(rng.standard_normal((16, 6)), dtype=jnp.float32)
    target = jnp.asarray(rng.standard_normal(16), dtype=jnp.float32)
    weights = jnp.asarray(rng.uniform(0.2, 2.5, size=16), dtype=jnp.float32)
    mask = jnp.asarray(np.arange(16) % 3 != 0)
    return pred, target, weights, mask


def _multivariate_fixture() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    rng = np.random.default_rng(2027)
    pred = jnp.asarray(rng.standard_normal((12, 5, 3)), dtype=jnp.float32)
    target = jnp.asarray(rng.standard_normal((12, 3)), dtype=jnp.float32)
    weights = jnp.asarray(rng.uniform(0.2, 2.5, size=12), dtype=jnp.float32)
    mask = jnp.asarray(np.arange(12) % 4 != 0)
    return pred, target, weights, mask


def _categorical_fixture() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    rng = np.random.default_rng(2028)
    logits = rng.standard_normal((12, 4))
    exp_logits = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs = jnp.asarray(exp_logits / exp_logits.sum(axis=-1, keepdims=True), dtype=jnp.float32)
    targets = jnp.asarray(rng.integers(0, 4, size=12), dtype=jnp.int32)
    weights = jnp.asarray(rng.uniform(0.2, 2.5, size=12), dtype=jnp.float32)
    mask = jnp.asarray(np.arange(12) % 3 != 0)
    return probs, targets, weights, mask


def _np_fair_crps_per_sample(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    m = pred.shape[1]
    err = np.mean(np.abs(pred - target[:, None]), axis=1)
    pair = np.abs(pred[:, :, None] - pred[:, None, :])
    spread = np.sum(pair, axis=(1, 2)) / (m * (m - 1))
    return err - 0.5 * spread


def _np_crps_per_sample(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    err = np.mean(np.abs(pred - target[:, None]), axis=1)
    pair = np.abs(pred[:, :, None] - pred[:, None, :])
    spread = np.mean(pair, axis=(1, 2))
    return err - 0.5 * spread


def _np_energy_per_sample(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    err = np.mean(np.linalg.norm(pred - target[:, None, :], axis=-1), axis=1)
    pair = np.linalg.norm(pred[:, :, None, :] - pred[:, None, :, :], axis=-1)
    return err - 0.5 * np.mean(pair, axis=(1, 2))


def _np_rps_per_sample(probs: np.ndarray, targets: np.ndarray) -> np.ndarray:
    cum_p = np.cumsum(probs, axis=-1)
    one_hot = np.eye(probs.shape[-1], dtype=np.float64)[targets]
    cum_o = np.cumsum(one_hot, axis=-1)
    return np.sum((cum_p - cum_o) ** 2, axis=-1)


def _np_ensemble_rps_per_sample(
    pred: np.ndarray, target: np.ndarray, thresholds: np.ndarray, *, fair: bool
) -> np.ndarray:
    below = (pred[:, :, None] <= thresholds[None, None, :]).astype(np.float64)
    p_cdf = np.mean(below, axis=1)
    t_cdf = (target[:, None] <= thresholds[None, :]).astype(np.float64)
    gap = (p_cdf - t_cdf) ** 2
    if fair:
        gap = gap - np.var(below, axis=1, ddof=1) / pred.shape[1]
    return np.sum(gap, axis=-1)


def _np_weighted_ssr(pred: np.ndarray, target: np.ndarray, w: np.ndarray) -> float:
    m = pred.shape[1]
    var = np.var(pred, axis=1, ddof=1)
    se = (np.mean(pred, axis=1) - target) ** 2
    mean_var = float(np.sum(w * var) / np.sum(w))
    unbiased_mse = float(np.sum(w * (se - var / m)) / np.sum(w))
    return float(np.sqrt(mean_var / unbiased_mse))


class TestWeightedAndMaskedValues:
    """Weighted and masked scores match independent float64 NumPy references."""

    def test_fair_crps_weighted_and_masked(self) -> None:
        pred, target, weights, mask = _ensemble_fixture()
        per_s = _np_fair_crps_per_sample(
            np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
        )
        w = np.where(np.asarray(mask), np.asarray(weights, dtype=np.float64), 0.0)
        expected = float(np.sum(w * per_s) / np.sum(w))

        got = fair_crps(pred, target, mask=mask, weights=weights)
        assert_forward_error(got, expected, condition=10.0, what="weighted masked fair_crps")

        subset = fair_crps(pred[mask], target[mask])
        assert_forward_error(
            fair_crps(pred, target, mask=mask), subset, condition=10.0, what="masked fair_crps"
        )

    def test_empirical_crps_weighted_and_masked(self) -> None:
        pred, target, weights, mask = _ensemble_fixture()
        per_s = _np_crps_per_sample(
            np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
        )
        w = np.where(np.asarray(mask), np.asarray(weights, dtype=np.float64), 0.0)
        expected = float(np.sum(w * per_s) / np.sum(w))

        got = crps(pred, target, mask=mask, weights=weights)
        assert_forward_error(got, expected, condition=10.0, what="weighted masked crps")

        subset = crps(pred[mask], target[mask])
        assert_forward_error(
            crps(pred, target, mask=mask), subset, condition=10.0, what="masked crps"
        )

    def test_energy_score_weighted_and_masked(self) -> None:
        pred, target, weights, mask = _multivariate_fixture()
        per_s = _np_energy_per_sample(
            np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
        )
        w = np.where(np.asarray(mask), np.asarray(weights, dtype=np.float64), 0.0)
        expected = float(np.sum(w * per_s) / np.sum(w))

        got = energy_score(pred, target, mask=mask, weights=weights)
        assert_forward_error(got, expected, condition=10.0, what="weighted masked energy_score")

        subset = energy_score(pred[mask], target[mask])
        assert_forward_error(
            energy_score(pred, target, mask=mask),
            subset,
            condition=10.0,
            what="masked energy_score",
        )

    def test_ranked_probability_score_weighted_and_masked(self) -> None:
        probs, targets, weights, mask = _categorical_fixture()
        per_s = _np_rps_per_sample(
            np.asarray(probs, dtype=np.float64), np.asarray(targets, dtype=np.int64)
        )
        w = np.where(np.asarray(mask), np.asarray(weights, dtype=np.float64), 0.0)
        expected = float(np.sum(w * per_s) / np.sum(w))

        got = ranked_probability_score(probs, targets, mask=mask, weights=weights)
        assert_forward_error(got, expected, condition=10.0, what="weighted masked rps")

        subset = ranked_probability_score(probs[mask], targets[mask])
        assert_forward_error(
            ranked_probability_score(probs, targets, mask=mask),
            subset,
            condition=10.0,
            what="masked rps",
        )

    @pytest.mark.parametrize("fair", [True, False])
    def test_ensemble_rps_weighted_and_masked(self, fair: bool) -> None:
        pred, target, weights, mask = _ensemble_fixture()
        thresholds = jnp.array([-1.0, 0.0, 1.0], dtype=jnp.float32)
        per_s = _np_ensemble_rps_per_sample(
            np.asarray(pred, dtype=np.float64),
            np.asarray(target, dtype=np.float64),
            np.asarray(thresholds, dtype=np.float64),
            fair=fair,
        )
        w = np.where(np.asarray(mask), np.asarray(weights, dtype=np.float64), 0.0)
        expected = float(np.sum(w * per_s) / np.sum(w))

        got = ensemble_ranked_probability_score(
            pred, target, thresholds=thresholds, fair=fair, mask=mask, weights=weights
        )
        assert_forward_error(got, expected, condition=10.0, what="weighted masked ensemble_rps")

        subset = ensemble_ranked_probability_score(
            pred[mask], target[mask], thresholds=thresholds, fair=fair
        )
        assert_forward_error(
            ensemble_ranked_probability_score(
                pred, target, thresholds=thresholds, fair=fair, mask=mask
            ),
            subset,
            condition=10.0,
            what="masked ensemble_rps",
        )

    def test_spread_skill_ratio_weighted_and_masked(self) -> None:
        rng = np.random.default_rng(99)
        pred = jnp.asarray(0.5 * rng.standard_normal((64, 8)), dtype=jnp.float32)
        target = jnp.asarray(rng.standard_normal(64), dtype=jnp.float32)
        weights = jnp.asarray(rng.uniform(0.2, 3.0, size=64), dtype=jnp.float32)
        mask = jnp.asarray(np.arange(64) % 4 != 0)
        w = np.where(np.asarray(mask), np.asarray(weights, dtype=np.float64), 0.0)
        expected = _np_weighted_ssr(
            np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64), w
        )

        got = spread_skill_ratio(pred, target, mask=mask, weights=weights)
        assert_forward_error(got, expected, condition=10.0, what="weighted masked ssr")

        subset = spread_skill_ratio(pred[mask], target[mask])
        assert_forward_error(
            spread_skill_ratio(pred, target, mask=mask), subset, condition=10.0, what="masked ssr"
        )


class TestReductionsAndEmptySelections:
    """Reduction modes and empty selections follow calibrax conventions."""

    def test_additive_reduction_modes(self) -> None:
        pred, target, weights, mask = _ensemble_fixture()
        per_sample = fair_crps(pred, target, reduction="none")
        assert per_sample.shape == (16,)
        assert_forward_error(
            fair_crps(pred, target, reduction="sum"),
            jnp.sum(per_sample),
            condition=10.0,
            what="fair_crps sum",
        )
        masked_none = fair_crps(pred, target, mask=mask, weights=weights, reduction="none")
        assert masked_none.shape == (16,)
        # Masked entries are zero under reduction="none".
        np.testing.assert_array_equal(
            np.asarray(masked_none)[~np.asarray(mask)],
            np.zeros(int(np.sum(~np.asarray(mask))), dtype=np.float32),
        )

        with pytest.raises(ValueError, match="Unknown reduction"):
            fair_crps(pred, target, reduction="invalid")

    def test_empty_selection_returns_zero_for_additive_and_nan_for_ssr(self) -> None:
        pred, target, _, _ = _ensemble_fixture()
        empty_mask = jnp.zeros(16, dtype=bool)
        zero_weights = jnp.zeros(16, dtype=jnp.float32)

        assert float(fair_crps(pred, target, mask=empty_mask)) == 0.0
        assert float(fair_crps(pred, target, weights=zero_weights)) == 0.0
        assert float(crps(pred, target, mask=empty_mask)) == 0.0

        mv_pred, mv_target, _, _ = _multivariate_fixture()
        assert float(energy_score(mv_pred, mv_target, mask=empty_mask[:12])) == 0.0

        probs, cat_targets, _, _ = _categorical_fixture()
        assert float(ranked_probability_score(probs, cat_targets, mask=empty_mask[:12])) == 0.0

        thresholds = jnp.array([-1.0, 0.0, 1.0], dtype=jnp.float32)
        assert (
            float(
                ensemble_ranked_probability_score(
                    pred, target, thresholds=thresholds, mask=empty_mask
                )
            )
            == 0.0
        )

        assert bool(jnp.isnan(spread_skill_ratio(pred, target, mask=empty_mask)))
        assert bool(jnp.isnan(spread_skill_ratio(pred, target, weights=zero_weights)))


class TestExcludedNanAndGradientHygiene:
    """Excluded NaNs poison neither values nor gradients; zero weights preserve d/dw."""

    def test_masked_nan_produces_finite_values_and_gradients(self) -> None:
        pred, target, weights, mask = _ensemble_fixture()
        bad_pred = pred.at[0, :].set(jnp.nan)
        bad_target = target.at[3].set(jnp.nan)

        for fn in (fair_crps, crps):
            val, (g_p, g_w) = jax.value_and_grad(
                lambda p, w, _fn=fn: _fn(p, bad_target, mask=mask, weights=w),
                argnums=(0, 1),
            )(bad_pred, weights)
            assert bool(jnp.isfinite(val))
            assert bool(jnp.all(jnp.isfinite(g_p)))
            assert bool(jnp.all(jnp.isfinite(g_w)))

        val_ssr, (g_p_ssr, g_w_ssr) = jax.value_and_grad(
            lambda p, w: spread_skill_ratio(p, bad_target, mask=mask, weights=w),
            argnums=(0, 1),
        )(bad_pred, weights)
        assert bool(jnp.isfinite(val_ssr))
        assert bool(jnp.all(jnp.isfinite(g_p_ssr)))
        assert bool(jnp.all(jnp.isfinite(g_w_ssr)))

        mv_pred, mv_target, mv_w, mv_mask = _multivariate_fixture()
        bad_mv_pred = mv_pred.at[0, :, :].set(jnp.nan)
        bad_mv_target = mv_target.at[4, :].set(jnp.nan)
        val_es, (g_p_es, g_w_es) = jax.value_and_grad(
            lambda p, w: energy_score(p, bad_mv_target, mask=mv_mask, weights=w),
            argnums=(0, 1),
        )(bad_mv_pred, mv_w)
        assert bool(jnp.isfinite(val_es))
        assert bool(jnp.all(jnp.isfinite(g_p_es)))
        assert bool(jnp.all(jnp.isfinite(g_w_es)))

        probs, cat_targets, cat_w, cat_mask = _categorical_fixture()
        bad_probs = probs.at[0, :].set(jnp.nan)
        val_rps, (g_p_rps, g_w_rps) = jax.value_and_grad(
            lambda p, w: ranked_probability_score(p, cat_targets, mask=cat_mask, weights=w),
            argnums=(0, 1),
        )(bad_probs, cat_w)
        assert bool(jnp.isfinite(val_rps))
        assert bool(jnp.all(jnp.isfinite(g_p_rps)))
        assert bool(jnp.all(jnp.isfinite(g_w_rps)))

    def test_zero_weight_finite_observation_preserves_influence_gradient(self) -> None:
        pred, target, weights, _ = _ensemble_fixture()
        w_with_zero = weights.at[0].set(0.0)
        g_w = jax.grad(lambda w: fair_crps(pred, target, weights=w))(w_with_zero)
        # Central difference for d/dw_0 at w_0 = 0 using float64 NumPy reference.
        per_s = _np_fair_crps_per_sample(
            np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
        )
        w64 = np.asarray(w_with_zero, dtype=np.float64)
        mean_val = float(np.sum(w64 * per_s) / np.sum(w64))
        expected_dw0 = float((per_s[0] - mean_val) / np.sum(w64))
        assert_forward_error(
            g_w[0], expected_dw0, condition=10.0, what="zero-weight fair_crps d/dw_0"
        )

    def test_jit_and_vmap_with_empty_bin_stay_finite(self) -> None:
        pred, target, weights, _ = _ensemble_fixture()
        bins = jnp.stack([jnp.zeros_like(weights), weights * (jnp.arange(16) < 8), weights])

        grad_fcrps = jax.jit(jax.vmap(jax.grad(lambda w: fair_crps(pred, target, weights=w))))
        assert bool(jnp.all(jnp.isfinite(grad_fcrps(bins))))

        grad_ssr = jax.jit(
            jax.vmap(jax.grad(lambda w: spread_skill_ratio(pred, target, weights=w)))
        )
        assert bool(jnp.all(jnp.isfinite(grad_ssr(bins))))
