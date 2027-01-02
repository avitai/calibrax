"""Mask, weight, and reduction support on probabilistic forecast scoring rules.

Verifies weighted and masked evaluation for ``fair_crps``, ``energy_score``,
``spread_skill_ratio``, ``ranked_probability_score``,
``ensemble_ranked_probability_score``, and ``regression.crps`` against
independent NumPy float64 references, physical subsetting, excluded-NaN
gradient hygiene, zero-weight influence derivatives, empty-selection contracts,
and JAX transform composition (``jit``, ``grad``, ``vmap``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics import MetricCollection, MetricRegistry, MetricSignature
from calibrax.metrics.functional.forecasting import (
    energy_score,
    ensemble_ranked_probability_score,
    fair_crps,
    ranked_probability_score,
    spread_skill_ratio,
)
from calibrax.metrics.functional.regression import (
    crps,
    per_sample_relative_l2,
    relative_l2_error,
)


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


def _np_pow2_scale_rows(
    pred: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_samples = pred.shape[0]
    max_abs = np.maximum(
        np.max(np.abs(pred.reshape(n_samples, -1)), axis=1),
        np.max(np.abs(target.reshape(n_samples, -1)), axis=1),
    )
    _, exp = np.frexp(max_abs)
    shift = np.where(max_abs > 0.0, exp - 1, 0)
    scale = np.ldexp(np.ones(n_samples, dtype=np.float64), shift)
    pred_s = np.ldexp(pred, -shift.reshape((n_samples,) + (1,) * (pred.ndim - 1)))
    target_s = np.ldexp(target, -shift.reshape((n_samples,) + (1,) * (target.ndim - 1)))
    return pred_s, target_s, scale


def _np_fair_crps_per_sample(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    m = pred.shape[1]
    pred_s, target_s, scale = _np_pow2_scale_rows(pred, target)
    err = np.mean(np.abs(pred_s - target_s[:, None]), axis=1)
    pair = np.abs(pred_s[:, :, None] - pred_s[:, None, :])
    spread = np.sum(pair, axis=(1, 2)) / (m * (m - 1))
    return scale * (err - 0.5 * spread)


def _np_crps_per_sample(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred_s, target_s, scale = _np_pow2_scale_rows(pred, target)
    err = np.mean(np.abs(pred_s - target_s[:, None]), axis=1)
    pair = np.abs(pred_s[:, :, None] - pred_s[:, None, :])
    spread = np.mean(pair, axis=(1, 2))
    return scale * (err - 0.5 * spread)


def _np_energy_per_sample(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred_s, target_s, scale = _np_pow2_scale_rows(pred, target)
    err = np.mean(np.linalg.norm(pred_s - target_s[:, None, :], axis=-1), axis=1)
    pair = np.linalg.norm(pred_s[:, :, None, :] - pred_s[:, None, :, :], axis=-1)
    return scale * (err - 0.5 * np.mean(pair, axis=(1, 2)))


def _np_rel_l2_per_sample(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    n_samples = pred.shape[0]
    pred_s, target_s, _ = _np_pow2_scale_rows(
        pred.reshape(n_samples, -1), target.reshape(n_samples, -1)
    )
    num = np.linalg.norm(pred_s - target_s, axis=1)
    den = np.linalg.norm(target_s, axis=1)
    return np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 0.0)


def _np_weighted_mean_influence_dw0(per_sample: np.ndarray, w: np.ndarray) -> float:
    w_tail = w[1:]
    w_sum = float(np.sum(w_tail))
    mean_tail = float(np.sum(w_tail * per_sample[1:]) / w_sum)
    return float((per_sample[0] - mean_tail) / w_sum)


def _np_weighted_ssr_influence_dw0(pred: np.ndarray, target: np.ndarray, w: np.ndarray) -> float:
    m = pred.shape[1]
    var = np.var(pred, axis=1, ddof=1)
    u = (np.mean(pred, axis=1) - target) ** 2 - var / m
    w_tail = w[1:]
    s_v = float(np.sum(w_tail * var[1:]))
    s_u = float(np.sum(w_tail * u[1:]))
    r_tail = float(np.sqrt(s_v / s_u))
    return float(0.5 / r_tail * (var[0] * s_u - u[0] * s_v) / (s_u * s_u))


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
        with jax.enable_x64(True):
            p64 = pred.astype(jnp.float64)
            t64 = target.astype(jnp.float64)
            w64 = weights.astype(jnp.float64)
            k_wm = mixed_condition_number(
                lambda p, t, wt: fair_crps(p, t, mask=mask, weights=wt), p64, t64, w64
            )
            k_m = mixed_condition_number(lambda p, t: fair_crps(p, t, mask=mask), p64, t64)
            ref_sub = fair_crps(p64[mask], t64[mask])

        got = fair_crps(pred, target, mask=mask, weights=weights)
        assert_forward_error(got, expected, condition=k_wm, what="weighted masked fair_crps")
        assert_forward_error(
            fair_crps(pred, target, mask=mask), ref_sub, condition=k_m, what="masked fair_crps"
        )
        assert_forward_error(
            fair_crps(pred[mask], target[mask]), ref_sub, condition=k_m, what="subset fair_crps"
        )

    def test_empirical_crps_weighted_and_masked(self) -> None:
        pred, target, weights, mask = _ensemble_fixture()
        per_s = _np_crps_per_sample(
            np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
        )
        w = np.where(np.asarray(mask), np.asarray(weights, dtype=np.float64), 0.0)
        expected = float(np.sum(w * per_s) / np.sum(w))
        with jax.enable_x64(True):
            p64 = pred.astype(jnp.float64)
            t64 = target.astype(jnp.float64)
            w64 = weights.astype(jnp.float64)
            k_wm = mixed_condition_number(
                lambda p, t, wt: crps(p, t, mask=mask, weights=wt), p64, t64, w64
            )
            k_m = mixed_condition_number(lambda p, t: crps(p, t, mask=mask), p64, t64)
            ref_sub = crps(p64[mask], t64[mask])

        got = crps(pred, target, mask=mask, weights=weights)
        assert_forward_error(got, expected, condition=k_wm, what="weighted masked crps")
        assert_forward_error(
            crps(pred, target, mask=mask), ref_sub, condition=k_m, what="masked crps"
        )
        assert_forward_error(
            crps(pred[mask], target[mask]), ref_sub, condition=k_m, what="subset crps"
        )

    def test_energy_score_weighted_and_masked(self) -> None:
        pred, target, weights, mask = _multivariate_fixture()
        per_s = _np_energy_per_sample(
            np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
        )
        w = np.where(np.asarray(mask), np.asarray(weights, dtype=np.float64), 0.0)
        expected = float(np.sum(w * per_s) / np.sum(w))
        with jax.enable_x64(True):
            p64 = pred.astype(jnp.float64)
            t64 = target.astype(jnp.float64)
            w64 = weights.astype(jnp.float64)
            k_wm = mixed_condition_number(
                lambda p, t, wt: energy_score(p, t, mask=mask, weights=wt), p64, t64, w64
            )
            k_m = mixed_condition_number(lambda p, t: energy_score(p, t, mask=mask), p64, t64)
            ref_sub = energy_score(p64[mask], t64[mask])

        got = energy_score(pred, target, mask=mask, weights=weights)
        assert_forward_error(got, expected, condition=k_wm, what="weighted masked energy_score")
        assert_forward_error(
            energy_score(pred, target, mask=mask),
            ref_sub,
            condition=k_m,
            what="masked energy_score",
        )
        assert_forward_error(
            energy_score(pred[mask], target[mask]),
            ref_sub,
            condition=k_m,
            what="subset energy_score",
        )

    def test_ranked_probability_score_weighted_and_masked(self) -> None:
        probs, targets, weights, mask = _categorical_fixture()
        per_s = _np_rps_per_sample(
            np.asarray(probs, dtype=np.float64), np.asarray(targets, dtype=np.int64)
        )
        w = np.where(np.asarray(mask), np.asarray(weights, dtype=np.float64), 0.0)
        expected = float(np.sum(w * per_s) / np.sum(w))
        with jax.enable_x64(True):
            p64 = probs.astype(jnp.float64)
            w64 = weights.astype(jnp.float64)
            k_wm = mixed_condition_number(
                lambda p, wt: ranked_probability_score(p, targets, mask=mask, weights=wt), p64, w64
            )
            k_m = mixed_condition_number(
                lambda p: ranked_probability_score(p, targets, mask=mask), p64
            )
            ref_sub = ranked_probability_score(p64[mask], targets[mask])

        got = ranked_probability_score(probs, targets, mask=mask, weights=weights)
        assert_forward_error(got, expected, condition=k_wm, what="weighted masked rps")
        assert_forward_error(
            ranked_probability_score(probs, targets, mask=mask),
            ref_sub,
            condition=k_m,
            what="masked rps",
        )
        assert_forward_error(
            ranked_probability_score(probs[mask], targets[mask]),
            ref_sub,
            condition=k_m,
            what="subset rps",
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
        with jax.enable_x64(True):
            p64 = pred.astype(jnp.float64)
            t64 = target.astype(jnp.float64)
            th64 = thresholds.astype(jnp.float64)
            w64 = weights.astype(jnp.float64)
            k_w = mixed_condition_number(
                lambda wt: ensemble_ranked_probability_score(
                    p64, t64, thresholds=th64, fair=fair, mask=mask, weights=wt
                ),
                w64,
            )
            ref_sub = ensemble_ranked_probability_score(
                p64[mask], t64[mask], thresholds=th64, fair=fair
            )
            unit_sub_w = jnp.ones((int(jnp.sum(mask)),), dtype=jnp.float64)
            k_m = mixed_condition_number(
                lambda wt: ensemble_ranked_probability_score(
                    p64[mask], t64[mask], thresholds=th64, fair=fair, weights=wt
                ),
                unit_sub_w,
            )

        got = ensemble_ranked_probability_score(
            pred, target, thresholds=thresholds, fair=fair, mask=mask, weights=weights
        )
        chex.assert_tree_all_finite(got)
        assert_forward_error(got, expected, condition=k_w, what="weighted masked ensemble_rps")
        got_masked = ensemble_ranked_probability_score(
            pred, target, thresholds=thresholds, fair=fair, mask=mask
        )
        got_subset = ensemble_ranked_probability_score(
            pred[mask], target[mask], thresholds=thresholds, fair=fair
        )
        chex.assert_tree_all_finite((got_masked, got_subset))
        assert_forward_error(
            got_masked,
            ref_sub,
            condition=k_m,
            what="masked ensemble_rps",
        )
        assert_forward_error(
            got_subset,
            ref_sub,
            condition=k_m,
            what="subset ensemble_rps",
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
        with jax.enable_x64(True):
            p64 = pred.astype(jnp.float64)
            t64 = target.astype(jnp.float64)
            w64 = weights.astype(jnp.float64)
            k_wm = mixed_condition_number(
                lambda p, t, wt: spread_skill_ratio(p, t, mask=mask, weights=wt), p64, t64, w64
            )
            k_m = mixed_condition_number(lambda p, t: spread_skill_ratio(p, t, mask=mask), p64, t64)
            ref_sub = spread_skill_ratio(p64[mask], t64[mask])

        got = spread_skill_ratio(pred, target, mask=mask, weights=weights)
        assert_forward_error(got, expected, condition=k_wm, what="weighted masked ssr")
        assert_forward_error(
            spread_skill_ratio(pred, target, mask=mask), ref_sub, condition=k_m, what="masked ssr"
        )
        assert_forward_error(
            spread_skill_ratio(pred[mask], target[mask]), ref_sub, condition=k_m, what="subset ssr"
        )


class TestReductionsAndEmptySelections:
    """Reduction modes and empty selections follow calibrax conventions."""

    def test_additive_reduction_modes(self) -> None:
        pred, target, weights, mask = _ensemble_fixture()
        per_sample = fair_crps(pred, target, reduction="none")
        assert per_sample.shape == (16,)
        with jax.enable_x64(True):
            p64 = pred.astype(jnp.float64)
            t64 = target.astype(jnp.float64)
            ref_sum = fair_crps(p64, t64, reduction="sum")
            k_sum = mixed_condition_number(lambda p, t: fair_crps(p, t, reduction="sum"), p64, t64)
        assert_forward_error(
            fair_crps(pred, target, reduction="sum"),
            ref_sum,
            condition=k_sum,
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
        per_s = _np_fair_crps_per_sample(
            np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
        )
        w64 = np.asarray(w_with_zero, dtype=np.float64)
        mean_val = float(np.sum(w64 * per_s) / np.sum(w64))
        expected_dw0 = float((per_s[0] - mean_val) / np.sum(w64))
        with jax.enable_x64(True):
            p64 = pred.astype(jnp.float64)
            t64 = target.astype(jnp.float64)
            wz64 = w_with_zero.astype(jnp.float64)
            k_dw0 = mixed_condition_number(
                lambda p, t, wt: jax.grad(lambda w_: fair_crps(p, t, weights=w_))(wt)[0],
                p64,
                t64,
                wz64,
            )
        assert_forward_error(
            g_w[0], expected_dw0, condition=k_dw0, what="zero-weight fair_crps d/dw_0"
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


class TestFloat64PreservationUnderX64:
    """Ensemble and probabilistic forecast scores preserve float64 precision under x64."""

    def test_univariate_ensemble_scores_preserve_float64(self) -> None:
        rng = np.random.default_rng(3030)
        pred_np = 0.5 * rng.standard_normal((24, 6))
        target_np = rng.standard_normal(24)
        w24_np = rng.uniform(0.3, 2.2, size=24)
        m24_np = np.arange(24) % 5 != 0
        thresh_np = np.array([-0.75, 0.0, 0.75], dtype=np.float64)
        w24_eff = np.where(m24_np, w24_np, 0.0)

        with jax.enable_x64(True):
            pred64 = jnp.asarray(pred_np, dtype=jnp.float64)
            target64 = jnp.asarray(target_np, dtype=jnp.float64)
            w24_64 = jnp.asarray(w24_np, dtype=jnp.float64)
            m24 = jnp.asarray(m24_np)
            thresh64 = jnp.asarray(thresh_np, dtype=jnp.float64)

            got_fcrps = fair_crps(pred64, target64, mask=m24, weights=w24_64)
            got_crps = crps(pred64, target64, mask=m24, weights=w24_64)
            got_ssr = spread_skill_ratio(pred64, target64, mask=m24, weights=w24_64)
            got_erps = ensemble_ranked_probability_score(
                pred64, target64, thresholds=thresh64, mask=m24, weights=w24_64
            )

            assert got_fcrps.dtype == jnp.float64
            assert got_crps.dtype == jnp.float64
            assert got_ssr.dtype == jnp.float64
            assert got_erps.dtype == jnp.float64

            k_fcrps = mixed_condition_number(
                lambda p, t, w: fair_crps(p, t, mask=m24, weights=w), pred64, target64, w24_64
            )
            k_crps = mixed_condition_number(
                lambda p, t, w: crps(p, t, mask=m24, weights=w), pred64, target64, w24_64
            )
            k_ssr = mixed_condition_number(
                lambda p, t, w: spread_skill_ratio(p, t, mask=m24, weights=w),
                pred64,
                target64,
                w24_64,
            )
            k_erps = mixed_condition_number(
                lambda w: ensemble_ranked_probability_score(
                    pred64, target64, thresholds=thresh64, mask=m24, weights=w
                ),
                w24_64,
            )

        chex.assert_tree_all_finite((got_fcrps, got_crps, got_ssr, got_erps))
        assert_forward_error(
            got_fcrps,
            float(np.sum(w24_eff * _np_fair_crps_per_sample(pred_np, target_np)) / np.sum(w24_eff)),
            condition=k_fcrps,
            what="float64 weighted masked fair_crps",
        )
        assert_forward_error(
            got_crps,
            float(np.sum(w24_eff * _np_crps_per_sample(pred_np, target_np)) / np.sum(w24_eff)),
            condition=k_crps,
            what="float64 weighted masked crps",
        )
        assert_forward_error(
            got_ssr,
            _np_weighted_ssr(pred_np, target_np, w24_eff),
            condition=k_ssr,
            what="float64 weighted masked spread_skill_ratio",
        )
        assert_forward_error(
            got_erps,
            float(
                np.sum(
                    w24_eff * _np_ensemble_rps_per_sample(pred_np, target_np, thresh_np, fair=True)
                )
                / np.sum(w24_eff)
            ),
            condition=k_erps,
            what="float64 weighted masked ensemble_rps",
        )

    def test_multivariate_and_categorical_scores_preserve_float64(self) -> None:
        rng = np.random.default_rng(3031)
        mv_pred_np = rng.standard_normal((16, 5, 3))
        mv_target_np = rng.standard_normal((16, 3))
        logits_np = rng.standard_normal((16, 4))
        exp_l = np.exp(logits_np - logits_np.max(axis=-1, keepdims=True))
        probs_np = exp_l / exp_l.sum(axis=-1, keepdims=True)
        cat_np = rng.integers(0, 4, size=16, dtype=np.int32)
        w16_np = rng.uniform(0.3, 2.2, size=16)
        m16_np = np.arange(16) % 4 != 0
        w16_eff = np.where(m16_np, w16_np, 0.0)

        with jax.enable_x64(True):
            mv_pred64 = jnp.asarray(mv_pred_np, dtype=jnp.float64)
            mv_target64 = jnp.asarray(mv_target_np, dtype=jnp.float64)
            w16_64 = jnp.asarray(w16_np, dtype=jnp.float64)
            m16 = jnp.asarray(m16_np)
            probs64 = jnp.asarray(probs_np, dtype=jnp.float64)
            cat32 = jnp.asarray(cat_np, dtype=jnp.int32)

            got_es = energy_score(mv_pred64, mv_target64, mask=m16, weights=w16_64)
            got_rps = ranked_probability_score(probs64, cat32, mask=m16, weights=w16_64)
            assert got_es.dtype == jnp.float64
            assert got_rps.dtype == jnp.float64

            k_es = mixed_condition_number(
                lambda p, t, w: energy_score(p, t, mask=m16, weights=w),
                mv_pred64,
                mv_target64,
                w16_64,
            )
            k_rps = mixed_condition_number(
                lambda p, w: ranked_probability_score(p, cat32, mask=m16, weights=w),
                probs64,
                w16_64,
            )

        assert_forward_error(
            got_es,
            float(
                np.sum(w16_eff * _np_energy_per_sample(mv_pred_np, mv_target_np)) / np.sum(w16_eff)
            ),
            condition=k_es,
            what="float64 weighted masked energy_score",
        )
        assert_forward_error(
            got_rps,
            float(np.sum(w16_eff * _np_rps_per_sample(probs_np, cat_np)) / np.sum(w16_eff)),
            condition=k_rps,
            what="float64 weighted masked rps",
        )

    def test_explicit_float32_inputs_remain_float32_under_x64(self) -> None:
        pred, target, _, mask = _ensemble_fixture()
        mv_pred, mv_target, _, mv_mask = _multivariate_fixture()
        probs, cat_targets, _, cat_mask = _categorical_fixture()
        thresholds = jnp.array([-0.5, 0.5], dtype=jnp.float32)

        with jax.enable_x64(True):
            assert fair_crps(pred, target, mask=mask).dtype == jnp.float32
            assert crps(pred, target, mask=mask).dtype == jnp.float32
            assert energy_score(mv_pred, mv_target, mask=mv_mask).dtype == jnp.float32
            assert spread_skill_ratio(pred, target, mask=mask).dtype == jnp.float32
            assert ranked_probability_score(probs, cat_targets, mask=cat_mask).dtype == jnp.float32
            assert (
                ensemble_ranked_probability_score(
                    pred, target, thresholds=thresholds, mask=mask
                ).dtype
                == jnp.float32
            )


class TestSharedCrpsKernelAndReverseModeMemory:
    """Shared CRPS kernel fuses antisymmetric spread JVP without O(N * M^2) tape buffers."""

    def test_reverse_mode_avoids_quadratic_member_temp_allocation(self) -> None:
        p_aval = jax.ShapeDtypeStruct((65_536, 32), jnp.float32)
        t_aval = jax.ShapeDtypeStruct((65_536,), jnp.float32)
        w_aval = jax.ShapeDtypeStruct((65_536,), jnp.float32)
        # Two (n_samples, n_members) = (65_536, 32) float32 buffers occupy
        # 2 * 65_536 * 32 * 4 = 16 MiB, whereas a single (65_536, 32, 32) float32
        # pairwise buffer occupies 256 MiB (> 268 MiB with int8 signs unfused).
        ceiling_bytes = 2 * 65_536 * 32 * 4
        for fn in (fair_crps, crps):
            bwd_ma = jax.jit(jax.grad(fn)).lower(p_aval, t_aval).compile().memory_analysis()
            assert bwd_ma is not None
            assert bwd_ma.temp_size_in_bytes < ceiling_bytes

            weighted_ma = (
                jax.jit(
                    jax.grad(
                        lambda p, t, w, _fn=fn: _fn(p, t, weights=w),
                        argnums=(0, 2),
                    )
                )
                .lower(p_aval, t_aval, w_aval)
                .compile()
                .memory_analysis()
            )
            assert weighted_ma is not None
            assert weighted_ma.temp_size_in_bytes < ceiling_bytes

    def test_tie_and_distinct_gradients_match_antisymmetric_subgradient(self) -> None:
        with jax.enable_x64(True):
            pred64 = jnp.array(
                [
                    [2.0, 2.0, 2.0, 2.0],
                    [1.0, 2.0, 2.0, 5.0],
                    [-0.0, 0.0, 1.5, -1.5],
                    [-1.2, 0.4, 1.7, 3.1],
                ],
                dtype=jnp.float64,
            )
            target64 = jnp.array([0.5, 1.5, 0.25, 0.9], dtype=jnp.float64)
            m = pred64.shape[1]

            # Cross-check sign-sum identity sum_j sign(x_i - x_j) == 2 * midrank_i - (M + 1).
            less = jnp.sum(pred64[:, :, None] > pred64[:, None, :], axis=2)
            equal_other = jnp.sum(pred64[:, :, None] == pred64[:, None, :], axis=2) - 1
            midrank = 1.0 + less + 0.5 * equal_other
            np.testing.assert_array_equal(
                np.asarray(jnp.sum(jnp.sign(pred64[:, :, None] - pred64[:, None, :]), axis=2)),
                np.asarray(2.0 * midrank - (m + 1.0)),
            )

            for fn, div in ((fair_crps, m * (m - 1)), (crps, m * m)):
                err_subgrad = jnp.sign(pred64 - target64[:, None]) / m
                spread_subgrad = (
                    jnp.sum(jnp.sign(pred64[:, :, None] - pred64[:, None, :]), axis=2) / div
                )
                expected_grad = (err_subgrad - spread_subgrad) / pred64.shape[0]
                k_sub = mixed_condition_number(
                    lambda e_t, s_t: (e_t - s_t) / pred64.shape[0],
                    err_subgrad,
                    spread_subgrad,
                )
                k_tie = mixed_condition_number(
                    lambda n_s: jnp.full((4,), 1.0 / (m * n_s), dtype=jnp.float64),
                    jnp.float64(pred64.shape[0]),
                )

                got_grad = jax.grad(fn)(pred64, target64)
                got_fwd = jax.jacfwd(lambda p, _fn=fn: _fn(p, target64))(pred64)
                chex.assert_tree_all_finite((got_grad, got_fwd))
                assert_forward_error(
                    got_grad, expected_grad, condition=k_sub, what="CRPS reverse subgradient"
                )
                assert_forward_error(
                    got_fwd, expected_grad, condition=k_sub, what="CRPS forward subgradient"
                )
                # All-equal members contribute zero spread gradient, leaving pure forecast-error sign.
                assert_forward_error(
                    got_grad[0],
                    jnp.full((4,), 1.0 / (m * pred64.shape[0]), dtype=jnp.float64),
                    condition=k_tie,
                    what="CRPS all-tie subgradient",
                )


class TestAtomicSampleRowSanitizationShapesAndNnx:
    """Atomic row sanitization at zero weight, per-sample shape refusals, and NNX training."""

    def test_partial_nan_at_zero_weight_neutralizes_entire_sample_row(self) -> None:
        pred, target, weights, _ = _ensemble_fixture()
        w_zero = weights.at[0].set(0.0)

        # Target NaN with non-zero finite ensemble at w_0 = 0 must neutralize row 0 to 0.0,
        # not evaluate fair_crps(pred[0], 0.0)!
        shifted_pred = pred.at[0, :].set(jnp.array([10.0, 12.0, 14.0, 16.0, 18.0, 20.0]))
        nan_target = target.at[0].set(jnp.nan)
        p_tail_np = np.asarray(shifted_pred[1:], dtype=np.float64)
        t_tail_np = np.asarray(target[1:], dtype=np.float64)
        w_tail_np = np.asarray(w_zero[1:], dtype=np.float64)
        tail_crps = _np_fair_crps_per_sample(p_tail_np, t_tail_np)
        expected_crps_dw0 = float(
            -np.sum(w_tail_np * tail_crps) / (np.sum(w_tail_np) * np.sum(w_tail_np))
        )
        with jax.enable_x64(True):
            p_tail64 = shifted_pred[1:].astype(jnp.float64)
            t_tail64 = target[1:].astype(jnp.float64)
            w_tail64 = w_zero[1:].astype(jnp.float64)
            k_crps_dw0 = mixed_condition_number(
                lambda p, t, w: -fair_crps(p, t, weights=w) / jnp.sum(w),
                p_tail64,
                t_tail64,
                w_tail64,
            )
        g_target_nan = jax.grad(lambda w: fair_crps(shifted_pred, nan_target, weights=w))(w_zero)
        chex.assert_tree_all_finite(g_target_nan)
        assert_forward_error(
            g_target_nan[0],
            expected_crps_dw0,
            condition=k_crps_dw0,
            what="zero-weight target-NaN row neutralization",
        )

        # Single-member NaN at w_0 = 0 must neutralize row 0 to 0.0, not score [0.0, pred[0, 1:]].
        member_nan_pred = shifted_pred.at[0, 0].set(jnp.nan)
        g_member_nan = jax.grad(lambda w: fair_crps(member_nan_pred, target, weights=w))(w_zero)
        chex.assert_tree_all_finite(g_member_nan)
        assert_forward_error(
            g_member_nan[0],
            expected_crps_dw0,
            condition=k_crps_dw0,
            what="zero-weight partial-member-NaN row neutralization",
        )

        # RPS NaN probability at w_0 = 0 must neutralize both probs[0] and one_hot(target[0])
        # so per_sample[0] == 0.0 rather than fabricating K - target[0].
        probs, cat_targets, cat_w, _ = _categorical_fixture()
        cat_w_zero = cat_w.at[0].set(0.0)
        probs_tail_np = np.asarray(probs[1:], dtype=np.float64)
        cat_tail_np = np.asarray(cat_targets[1:], dtype=np.int64)
        cat_w_tail_np = np.asarray(cat_w_zero[1:], dtype=np.float64)
        tail_rps = _np_rps_per_sample(probs_tail_np, cat_tail_np)
        expected_rps_dw0 = float(
            -np.sum(cat_w_tail_np * tail_rps) / (np.sum(cat_w_tail_np) * np.sum(cat_w_tail_np))
        )
        with jax.enable_x64(True):
            probs_tail64 = probs[1:].astype(jnp.float64)
            cat_w_tail64 = cat_w_zero[1:].astype(jnp.float64)
            k_rps_dw0 = mixed_condition_number(
                lambda p, w: -ranked_probability_score(p, cat_targets[1:], weights=w) / jnp.sum(w),
                probs_tail64,
                cat_w_tail64,
            )
        g_rps_nan = jax.grad(
            lambda w: ranked_probability_score(probs.at[0, 1].set(jnp.nan), cat_targets, weights=w)
        )(cat_w_zero)
        chex.assert_tree_all_finite(g_rps_nan)
        assert_forward_error(
            g_rps_nan[0],
            expected_rps_dw0,
            condition=k_rps_dw0,
            what="zero-weight RPS NaN row neutralization",
        )

    @pytest.mark.parametrize("bad_value", [2.0, float("nan"), float("inf"), float("-inf"), 1e30])
    def test_masked_slot_has_exact_zero_weight_gradient_including_overflow(
        self, bad_value: float
    ) -> None:
        pred, target, weights, _ = _ensemble_fixture()
        keep = jnp.ones(16, dtype=bool).at[1].set(False)
        poisoned_pred = pred.at[1, :].set(bad_value)
        poisoned_target = target.at[1].set(bad_value)

        g_crps = jax.grad(
            lambda w: fair_crps(poisoned_pred, poisoned_target, mask=keep, weights=w)
        )(weights)
        g_ssr = jax.grad(
            lambda w: spread_skill_ratio(poisoned_pred, poisoned_target, mask=keep, weights=w)
        )(weights)
        assert float(g_crps[1]) == 0.0
        assert float(g_ssr[1]) == 0.0
        assert bool(jnp.all(jnp.isfinite(g_crps)))
        assert bool(jnp.all(jnp.isfinite(g_ssr)))

    def test_sum_reduction_all_zero_weights_and_float_mask_parity(self) -> None:
        pred, target, _, mask = _ensemble_fixture()
        zero_w = jnp.zeros(16, dtype=jnp.float32)
        grad_all_zero = jax.grad(lambda w: fair_crps(pred, target, weights=w, reduction="sum"))(
            zero_w
        )
        per_sample = fair_crps(pred, target, reduction="none")
        np.testing.assert_array_equal(np.asarray(grad_all_zero), np.asarray(per_sample))

        float_mask = mask.astype(jnp.float32)
        assert float(fair_crps(pred, target, mask=float_mask)) == float(
            fair_crps(pred, target, mask=mask)
        )
        assert float(spread_skill_ratio(pred, target, mask=float_mask)) == float(
            spread_skill_ratio(pred, target, mask=mask)
        )

    def test_non_sample_mask_and_weight_shapes_are_refused(self) -> None:
        single_pred = jnp.ones((1, 6), dtype=jnp.float32)
        single_target = jnp.ones((1,), dtype=jnp.float32)
        with pytest.raises(ValueError, match="must be per sample"):
            fair_crps(single_pred, single_target, weights=jnp.ones((1, 6), dtype=jnp.float32))
        with pytest.raises(ValueError, match="must be per sample"):
            fair_crps(single_pred, single_target, mask=jnp.ones((1, 1), dtype=bool))
        with pytest.raises(ValueError, match="must be per sample"):
            spread_skill_ratio(
                single_pred, single_target, weights=jnp.ones((6,), dtype=jnp.float32)
            )
        with pytest.raises(ValueError, match="must be per sample"):
            ranked_probability_score(
                jnp.ones((1, 4), dtype=jnp.float32),
                jnp.zeros((1,), dtype=jnp.int32),
                weights=jnp.ones((1, 4), dtype=jnp.float32),
            )
        with pytest.raises(ValueError, match="probabilities must have shape"):
            ranked_probability_score(
                jnp.asarray(1.0, dtype=jnp.float32), jnp.asarray(0, dtype=jnp.int32)
            )
        with pytest.raises(ValueError, match="targets must have shape"):
            ranked_probability_score(
                jnp.ones((4,), dtype=jnp.float32), jnp.zeros((1,), dtype=jnp.int32)
            )
        with pytest.raises(ValueError, match="targets must have shape"):
            ranked_probability_score(
                jnp.ones((2, 4), dtype=jnp.float32), jnp.zeros((3,), dtype=jnp.int32)
            )
        assert (
            float(
                ranked_probability_score(
                    jnp.array([[0.0, 1.0, 0.0]]), jnp.asarray(1, dtype=jnp.int32)
                )
            )
            == 0.0
        )
        with pytest.raises(ValueError, match="must be per sample"):
            energy_score(
                jnp.ones((1, 4, 2), dtype=jnp.float32),
                jnp.ones((1, 2), dtype=jnp.float32),
                mask=jnp.ones((1, 4), dtype=bool),
            )
        # Forecast registry collection filters to same-shape (predictions, targets) metrics;
        # ranked_probability_score carries MetricSignature.CUSTOM so compute_functional succeeds.
        assert MetricRegistry().get("ranked_probability_score").signature == MetricSignature.CUSTOM
        pred_f, target_f, _, _ = _ensemble_fixture()
        collection = MetricCollection.from_registry(domain="forecasting")
        assert "ranked_probability_score" not in collection.names
        results = collection.compute_functional(pred_f, target_f[:, None].repeat(6, axis=1))
        assert len(results) > 0

    def test_python_list_inputs_work_across_all_forecast_scores_and_x64(self) -> None:
        ens_list: Any = [[0.1, 0.4, 0.3], [0.8, 1.2, 1.0]]
        target_list: Any = [0.2, 1.1]
        mv_list: Any = [
            [[0.1, 0.2], [0.4, 0.5], [0.3, 0.1]],
            [[0.9, 1.0], [1.1, 1.2], [0.8, 0.9]],
        ]
        mv_target_list: Any = [[0.2, 0.3], [1.0, 1.1]]
        probs_list: Any = [[0.2, 0.5, 0.3], [0.1, 0.2, 0.7]]
        cat_list: Any = [1, 2]
        thresh_list: Any = [0.0, 0.5, 1.0]
        mask_list: Any = [True, True]
        weight_list: Any = [1.0, 2.0]
        single_ens: Any = [[0.1, 0.4, 0.3]]
        single_tgt: Any = [0.2]

        assert fair_crps(ens_list, target_list, mask=mask_list, weights=weight_list).dtype == (
            jnp.float32
        )
        assert crps(ens_list, target_list, mask=mask_list, weights=weight_list).dtype == (
            jnp.float32
        )
        assert (
            energy_score(mv_list, mv_target_list, mask=mask_list, weights=weight_list).dtype
            == jnp.float32
        )
        assert (
            spread_skill_ratio(ens_list, target_list, mask=mask_list, weights=weight_list).dtype
            == jnp.float32
        )
        assert (
            ranked_probability_score(
                probs_list, cat_list, mask=mask_list, weights=weight_list
            ).dtype
            == jnp.float32
        )
        assert (
            ensemble_ranked_probability_score(
                ens_list,
                target_list,
                thresholds=thresh_list,
                mask=mask_list,
                weights=weight_list,
            ).dtype
            == jnp.float32
        )

        with jax.enable_x64(True):
            assert fair_crps(single_ens, single_tgt).dtype == jnp.float64
            assert crps(single_ens, single_tgt).dtype == jnp.float64
            assert energy_score(mv_list, mv_target_list).dtype == jnp.float64
            assert spread_skill_ratio(ens_list, target_list, weights=weight_list).dtype == (
                jnp.float64
            )
            assert ranked_probability_score(probs_list, cat_list).dtype == jnp.float64
            assert (
                ensemble_ranked_probability_score(
                    ens_list, target_list, thresholds=thresh_list
                ).dtype
                == jnp.float64
            )
            int_ens = jnp.array([[1, 2, 4], [2, 3, 6]], dtype=jnp.int32)
            int_tgt = jnp.array([0, 10], dtype=jnp.int32)
            int_mv = jnp.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=jnp.int32)
            int_mv_t = jnp.array([[0, 0], [1, 1]], dtype=jnp.int32)
            int_th = jnp.array([1, 3, 5], dtype=jnp.int32)
            assert fair_crps(int_ens, int_tgt).dtype == jnp.float32
            assert crps(int_ens, int_tgt).dtype == jnp.float32
            assert energy_score(int_mv, int_mv_t).dtype == jnp.float32
            assert spread_skill_ratio(int_ens, int_tgt).dtype == jnp.float32
            assert ranked_probability_score(int_ens[:, :2], int_tgt > 0).dtype == jnp.float32
            assert (
                ensemble_ranked_probability_score(int_ens, int_tgt, thresholds=int_th).dtype
                == jnp.float32
            )

    def test_spread_skill_ratio_zero_variance_gradient_matches_weighted_path(self) -> None:
        zero_var_pred = jnp.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], dtype=jnp.float32)
        target = jnp.array([0.5, 2.75], dtype=jnp.float32)
        unit_w = jnp.ones(2, dtype=jnp.float32)

        unweighted_val, unweighted_grad = jax.value_and_grad(spread_skill_ratio)(
            zero_var_pred, target
        )
        weighted_val, weighted_grad = jax.value_and_grad(
            lambda p: spread_skill_ratio(p, target, weights=unit_w)
        )(zero_var_pred)
        assert float(unweighted_val) == 0.0
        assert float(weighted_val) == 0.0
        np.testing.assert_array_equal(np.asarray(unweighted_grad), np.zeros((2, 3), np.float32))
        np.testing.assert_array_equal(np.asarray(weighted_grad), np.zeros((2, 3), np.float32))

    @pytest.mark.parametrize(
        ("fn", "np_per_sample"),
        [
            (fair_crps, _np_fair_crps_per_sample),
            (crps, _np_crps_per_sample),
        ],
        ids=["fair_crps", "crps"],
    )
    def test_zero_weight_near_float32_max_does_not_overflow_to_nan(
        self,
        fn: Callable[..., jax.Array],
        np_per_sample: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> None:
        huge = jnp.float32(3.0e38)
        half_huge = jnp.float32(1.5e38)
        # Asymmetric [huge, 0.5*huge, -huge] against target -huge scores +0.5*huge = 1.5e38 for
        # fair_crps and +(13/18)*huge for crps, so dropping row 0 would collapse d/dw_0 by 10^38.
        pred_ens = jnp.array(
            [[huge, half_huge, -huge], [0.5, 0.8, 1.1], [1.0, 1.3, 1.6]], jnp.float32
        )
        target_ens = jnp.array([-huge, -1.5, 4.0], jnp.float32)
        weights = jnp.array([0.0, 1.0, 2.0], jnp.float32)

        val, (grad_p, grad_w) = jax.value_and_grad(
            lambda p, w: fn(p, target_ens, weights=w),
            argnums=(0, 1),
        )(pred_ens, weights)
        chex.assert_tree_all_finite((val, grad_p, grad_w))
        p_np = np.asarray(pred_ens, dtype=np.float64)
        t_np = np.asarray(target_ens, dtype=np.float64)
        w_np = np.asarray(weights, dtype=np.float64)
        per_s_np = np_per_sample(p_np, t_np)
        assert per_s_np[0] > 1.0e38
        ref_val = float(np.sum(w_np[1:] * per_s_np[1:]) / np.sum(w_np[1:]))
        ref_dw0 = _np_weighted_mean_influence_dw0(per_s_np, w_np)
        assert ref_dw0 > 1.0e37
        with jax.enable_x64(True):
            p64 = pred_ens.astype(jnp.float64)
            t64 = target_ens.astype(jnp.float64)
            w64 = weights.astype(jnp.float64)
            k_val = mixed_condition_number(
                lambda p, t, w: fn(p, t, weights=w), p64[1:], t64[1:], w64[1:]
            )
            k_dw0 = mixed_condition_number(
                lambda p, t, w: jax.grad(lambda w_: fn(p, t, weights=w_))(w)[0],
                p64,
                t64,
                w64,
            )
        assert_forward_error(val, ref_val, condition=k_val, what=f"zero-weight 3e38 {fn.__name__}")
        assert_forward_error(
            grad_w[0], ref_dw0, condition=k_dw0, what=f"zero-weight 3e38 {fn.__name__} d/dw_0"
        )

    @pytest.mark.parametrize(
        "scale_mag",
        [1.5e38, 0.99 * float(np.sqrt(np.finfo(np.float32).max)) / 2.0],
        ids=["1.5e38", "half_sqrt_max"],
    )
    def test_zero_weight_extreme_energy_score_and_relative_l2_rescale_cleanly(
        self, scale_mag: float
    ) -> None:
        mag = jnp.float32(scale_mag)
        weights = jnp.array([0.0, 1.0, 2.0], jnp.float32)
        w_np = np.asarray(weights, dtype=np.float64)
        mv_pred = jnp.array(
            [
                [[mag, mag], [-mag, mag]],
                [[0.5, 0.2], [1.0, 0.8]],
                [[1.0, 1.5], [2.0, 2.5]],
            ],
            dtype=jnp.float32,
        )
        mv_target = jnp.array([[-mag, -mag], [0.6, 0.4], [1.4, 2.0]], dtype=jnp.float32)
        val_es, (grad_es_p, grad_es_w) = jax.value_and_grad(
            lambda p, w: energy_score(p, mv_target, weights=w),
            argnums=(0, 1),
        )(mv_pred, weights)
        chex.assert_tree_all_finite((val_es, grad_es_p, grad_es_w))
        es_per_s = _np_energy_per_sample(
            np.asarray(mv_pred, dtype=np.float64), np.asarray(mv_target, dtype=np.float64)
        )
        ref_es = float(np.sum(w_np[1:] * es_per_s[1:]) / np.sum(w_np[1:]))
        ref_es_dw0 = _np_weighted_mean_influence_dw0(es_per_s, w_np)
        with jax.enable_x64(True):
            mvp64 = mv_pred.astype(jnp.float64)
            mvt64 = mv_target.astype(jnp.float64)
            w64 = weights.astype(jnp.float64)
            k_es = mixed_condition_number(
                lambda p, t, w: energy_score(p, t, weights=w), mvp64[1:], mvt64[1:], w64[1:]
            )
            k_es_dw0 = mixed_condition_number(
                lambda p, t, w: jax.grad(lambda w_: energy_score(p, t, weights=w_))(w)[0],
                mvp64,
                mvt64,
                w64,
            )
        assert_forward_error(
            val_es, ref_es, condition=k_es, what="zero-weight extreme energy_score"
        )
        assert_forward_error(
            grad_es_w[0],
            ref_es_dw0,
            condition=k_es_dw0,
            what="zero-weight extreme energy_score d/dw_0",
        )

        field_p = jnp.array([[mag, mag], [1.2, 0.8], [2.1, 1.9]], dtype=jnp.float32)
        field_t = jnp.array([[-mag, mag], [1.0, 1.0], [2.0, 2.0]], dtype=jnp.float32)
        val_rel, (grad_rel_p, grad_rel_w) = jax.value_and_grad(
            lambda p, w: relative_l2_error(p, field_t, weights=w),
            argnums=(0, 1),
        )(field_p, weights)
        chex.assert_tree_all_finite((val_rel, grad_rel_p, grad_rel_w))
        rel_per_s = _np_rel_l2_per_sample(
            np.asarray(field_p, dtype=np.float64), np.asarray(field_t, dtype=np.float64)
        )
        ref_rel = float(np.sum(w_np[1:] * rel_per_s[1:]) / np.sum(w_np[1:]))
        ref_rel_dw0 = _np_weighted_mean_influence_dw0(rel_per_s, w_np)
        with jax.enable_x64(True):
            fp64 = field_p.astype(jnp.float64)
            ft64 = field_t.astype(jnp.float64)
            k_rel = mixed_condition_number(
                lambda p, t, w: relative_l2_error(p, t, weights=w), fp64[1:], ft64[1:], w64[1:]
            )
            k_rel_dw0 = mixed_condition_number(
                lambda p, t, w: jax.grad(lambda w_: relative_l2_error(p, t, weights=w_))(w)[0],
                fp64,
                ft64,
                w64,
            )
        assert_forward_error(
            val_rel, ref_rel, condition=k_rel, what="zero-weight extreme relative_l2_error"
        )
        assert_forward_error(
            grad_rel_w[0],
            ref_rel_dw0,
            condition=k_rel_dw0,
            what="zero-weight extreme relative_l2_error d/dw_0",
        )

    def test_large_finite_zero_weighted_row_preserves_influence_and_masked_ssr(self) -> None:
        rng = np.random.default_rng(5050)
        row_large = jnp.linspace(7.0e17, 7.8e17, 50, dtype=jnp.float32)
        tail_pred = jnp.asarray(0.4 * rng.standard_normal((3, 50)), dtype=jnp.float32)
        pred50 = jnp.concatenate([row_large[None, :], tail_pred], axis=0)
        target50 = jnp.array([0.0, -2.0, 2.5, -1.8], dtype=jnp.float32)
        w50 = jnp.array([0.0, 1.0, 1.5, 2.0], dtype=jnp.float32)
        thresholds50 = jnp.array([-1.0, 0.0, 1.0], dtype=jnp.float32)
        pred50_np = np.asarray(pred50, dtype=np.float64)
        target50_np = np.asarray(target50, dtype=np.float64)
        w50_np = np.asarray(w50, dtype=np.float64)
        thresh50_np = np.asarray(thresholds50, dtype=np.float64)

        def _check_influence(
            name: str,
            fn32: Callable[..., jax.Array],
            fn64: Callable[..., jax.Array],
            analytic_dw0: float,
        ) -> None:
            dw0 = jax.grad(lambda w_: fn32(pred50, target50, w_))(w50)[0]
            with jax.enable_x64(True):
                p64 = pred50.astype(jnp.float64)
                t64 = target50.astype(jnp.float64)
                w64 = w50.astype(jnp.float64)
                k_dw0 = mixed_condition_number(
                    lambda w_: jax.grad(lambda ww: fn64(p64, t64, ww))(w_)[0],
                    w64,
                )
            chex.assert_tree_all_finite(dw0)
            assert math.isfinite(analytic_dw0)
            assert_forward_error(
                dw0, analytic_dw0, condition=k_dw0, what=f"7.4e17 M=50 {name} d/dw_0"
            )

        _check_influence(
            "fair_crps",
            lambda p, t, w: fair_crps(p, t, weights=w),
            lambda p, t, w: fair_crps(p, t, weights=w),
            _np_weighted_mean_influence_dw0(
                _np_fair_crps_per_sample(pred50_np, target50_np), w50_np
            ),
        )
        with jax.enable_x64(True):
            thresholds50_64 = thresholds50.astype(jnp.float64)
        _check_influence(
            "ensemble_rps",
            lambda p, t, w: ensemble_ranked_probability_score(
                p, t, thresholds=thresholds50, weights=w
            ),
            lambda p, t, w: ensemble_ranked_probability_score(
                p, t, thresholds=thresholds50_64, weights=w
            ),
            _np_weighted_mean_influence_dw0(
                _np_ensemble_rps_per_sample(pred50_np, target50_np, thresh50_np, fair=True),
                w50_np,
            ),
        )
        _check_influence(
            "spread_skill_ratio",
            lambda p, t, w: spread_skill_ratio(p, t, weights=w),
            lambda p, t, w: spread_skill_ratio(p, t, weights=w),
            _np_weighted_ssr_influence_dw0(pred50_np, target50_np, w50_np),
        )

        # For squared-term spread_skill_ratio on a positive-unbiased-MSE fixture, masking discards
        # 3e38 while zero weight discards NaN.
        huge = jnp.float32(3.0e38)
        ssr_pred = jnp.array([[huge, -huge, huge], [0.5, 0.8, 1.1], [1.0, 1.3, 1.6]], jnp.float32)
        ssr_target = jnp.array([huge, -1.5, 4.0], jnp.float32)
        ssr_mask = jnp.array([False, True, True])
        ssr_w = jnp.array([0.0, 1.0, 2.0], jnp.float32)
        val_masked, (gp_m, gw_m) = jax.value_and_grad(
            lambda p, w: spread_skill_ratio(p, ssr_target, mask=ssr_mask, weights=w),
            argnums=(0, 1),
        )(ssr_pred, jnp.array([1.0, 1.0, 2.0], jnp.float32))
        val_nan_w, (gp_n, gw_n) = jax.value_and_grad(
            lambda p, w: spread_skill_ratio(p, ssr_target.at[0].set(jnp.nan), weights=w),
            argnums=(0, 1),
        )(ssr_pred.at[0, :].set(jnp.nan), ssr_w)
        chex.assert_tree_all_finite((val_masked, gp_m, gw_m, val_nan_w, gp_n, gw_n))
        clean_ssr = _np_weighted_ssr(
            np.asarray(ssr_pred[1:], dtype=np.float64),
            np.asarray(ssr_target[1:], dtype=np.float64),
            np.asarray(ssr_w[1:], dtype=np.float64),
        )
        with jax.enable_x64(True):
            sp64 = ssr_pred[1:].astype(jnp.float64)
            st64 = ssr_target[1:].astype(jnp.float64)
            sw64 = ssr_w[1:].astype(jnp.float64)
            k_ssr = mixed_condition_number(
                lambda p, t, w: spread_skill_ratio(p, t, weights=w), sp64, st64, sw64
            )
        assert math.isfinite(clean_ssr)
        assert_forward_error(val_masked, clean_ssr, condition=k_ssr, what="masked 3e38 ssr")
        assert_forward_error(val_nan_w, clean_ssr, condition=k_ssr, what="zero-weight NaN ssr")

    @pytest.mark.parametrize("half_dtype", [jnp.float16, jnp.bfloat16], ids=["float16", "bfloat16"])
    def test_half_precision_inputs_promote_to_float32_without_pairwise_overflow(
        self, half_dtype: jnp.dtype
    ) -> None:
        rng = np.random.default_rng(6101)
        # 512 ensemble members produce 512^2 = 262,144 pairwise differences whose sum (~2.9e5)
        # exceeds float16 max (65,504), overflowing to -inf unless promoted to >= float32.
        pred_512 = jnp.asarray(rng.standard_normal((8, 512)), dtype=half_dtype)
        target_512 = jnp.asarray(rng.standard_normal(8), dtype=half_dtype)
        got_512 = fair_crps(pred_512, target_512)
        assert got_512.dtype == jnp.float32
        chex.assert_tree_all_finite(got_512)
        expected_512 = float(
            np.mean(
                _np_fair_crps_per_sample(
                    np.asarray(pred_512, dtype=np.float64),
                    np.asarray(target_512, dtype=np.float64),
                )
            )
        )
        with jax.enable_x64(True):
            assert fair_crps(pred_512, target_512).dtype == jnp.float32
            k_512 = mixed_condition_number(
                fair_crps, pred_512.astype(jnp.float64), target_512.astype(jnp.float64)
            )
        assert_forward_error(
            got_512, expected_512, condition=k_512, what=f"{half_dtype} 512-member fair_crps"
        )

        mv_p = jnp.asarray(rng.standard_normal((8, 6, 3)), dtype=half_dtype)
        mv_t = jnp.asarray(rng.standard_normal((8, 3)), dtype=half_dtype)
        got_es = energy_score(mv_p, mv_t)
        got_crps = crps(pred_512[:, :16], target_512)
        got_ssr = spread_skill_ratio(pred_512[:, :16], target_512)
        probs_h = jnp.asarray(np.full((8, 4), 0.25, dtype=np.float32), dtype=half_dtype)
        cat_t = jnp.arange(8, dtype=jnp.int32) % 4
        got_rps = ranked_probability_score(probs_h, cat_t)
        thresh_h = jnp.asarray([-0.5, 0.0, 0.5], dtype=half_dtype)
        got_erps = ensemble_ranked_probability_score(
            pred_512[:, :16], target_512, thresholds=thresh_h
        )
        got_rel_ps = per_sample_relative_l2(pred_512[:, :16], pred_512[:, 16:32])
        got_rel = relative_l2_error(pred_512[:, :16], pred_512[:, 16:32])
        for out in (got_es, got_crps, got_ssr, got_rps, got_erps, got_rel_ps, got_rel):
            assert out.dtype == jnp.float32
            chex.assert_tree_all_finite(out)
        expected_es = float(
            np.mean(
                _np_energy_per_sample(
                    np.asarray(mv_p, dtype=np.float64), np.asarray(mv_t, dtype=np.float64)
                )
            )
        )
        with jax.enable_x64(True):
            k_es = mixed_condition_number(
                energy_score, mv_p.astype(jnp.float64), mv_t.astype(jnp.float64)
            )
        assert_forward_error(got_es, expected_es, condition=k_es, what=f"{half_dtype} energy_score")

    @pytest.mark.parametrize("int_dtype", [jnp.uint8, jnp.int32], ids=["uint8", "int32"])
    def test_integer_inputs_in_per_sample_and_reduced_relative_l2(
        self, int_dtype: jnp.dtype
    ) -> None:
        pred_i = jnp.array([[3, 7, 11, 15], [10, 20, 30, 40], [5, 5, 5, 5]], dtype=int_dtype)
        target_i = jnp.array([[2, 5, 9, 12], [12, 18, 27, 42], [4, 6, 4, 6]], dtype=int_dtype)
        mask = jnp.array([True, True, False])
        weights = jnp.array([1.0, 2.0, 0.5], dtype=jnp.float32)

        got_ps = per_sample_relative_l2(pred_i, target_i)
        got_unmasked = relative_l2_error(pred_i, target_i)
        got_weighted = relative_l2_error(pred_i, target_i, mask=mask, weights=weights)
        assert got_ps.dtype == jnp.float32
        assert got_unmasked.dtype == jnp.float32
        assert got_weighted.dtype == jnp.float32
        chex.assert_tree_all_finite((got_ps, got_unmasked, got_weighted))

        expected_ps = _np_rel_l2_per_sample(
            np.asarray(pred_i, dtype=np.float64), np.asarray(target_i, dtype=np.float64)
        )
        expected_unmasked = float(np.mean(expected_ps))
        expected_weighted = float((1.0 * expected_ps[0] + 2.0 * expected_ps[1]) / 3.0)
        with jax.enable_x64(True):
            assert per_sample_relative_l2(pred_i, target_i).dtype == jnp.float32
            assert relative_l2_error(pred_i, target_i).dtype == jnp.float32
            p64 = pred_i.astype(jnp.float64)
            t64 = target_i.astype(jnp.float64)
            assert per_sample_relative_l2(p64, t64).dtype == jnp.float64
            assert relative_l2_error(p64, t64).dtype == jnp.float64
            k_ps = mixed_condition_number(per_sample_relative_l2, p64, t64)
            k_unmasked = mixed_condition_number(relative_l2_error, p64, t64)
            k_weighted = mixed_condition_number(
                lambda p, t, w: relative_l2_error(p, t, mask=mask, weights=w),
                p64,
                t64,
                weights.astype(jnp.float64),
            )
        assert_forward_error(got_ps, expected_ps, condition=k_ps, what=f"{int_dtype} per_sample")
        assert_forward_error(
            got_unmasked, expected_unmasked, condition=k_unmasked, what=f"{int_dtype} rel_l2"
        )
        assert_forward_error(
            got_weighted, expected_weighted, condition=k_weighted, what=f"{int_dtype} weighted"
        )

    def test_high_dimensional_5e17_energy_score_and_relative_l2_do_not_overflow(self) -> None:
        # 1024 / 4096 components near 5e17 have per-element magnitudes ~2e18 (< sqrt(f32_max)/8),
        # yet their unscaled sum of squares (~1024 * (5e17)^2 = 2.56e38 / ~1e39) overflows float32.
        rng = np.random.default_rng(7109)
        mv_p = jnp.asarray(5.0e17 * rng.standard_normal((2, 8, 1024)), dtype=jnp.float32)
        mv_t = jnp.asarray(5.0e17 * rng.standard_normal((2, 1024)), dtype=jnp.float32)
        val_es, grad_es = jax.value_and_grad(energy_score)(mv_p, mv_t)
        chex.assert_tree_all_finite((val_es, grad_es))
        expected_es = float(
            np.mean(
                _np_energy_per_sample(
                    np.asarray(mv_p, dtype=np.float64), np.asarray(mv_t, dtype=np.float64)
                )
            )
        )
        with jax.enable_x64(True):
            k_es = mixed_condition_number(
                energy_score, mv_p.astype(jnp.float64), mv_t.astype(jnp.float64)
            )
        assert_forward_error(val_es, expected_es, condition=k_es, what="1024-dim 5e17 energy_score")

        field_p = jnp.asarray(5.0e17 * rng.standard_normal((2, 4096)), dtype=jnp.float32)
        field_t = jnp.asarray(5.0e17 * rng.standard_normal((2, 4096)), dtype=jnp.float32)
        got_ps = per_sample_relative_l2(field_p, field_t)
        val_rel, grad_rel = jax.value_and_grad(relative_l2_error)(field_p, field_t)
        chex.assert_tree_all_finite((got_ps, val_rel, grad_rel))
        expected_ps = _np_rel_l2_per_sample(
            np.asarray(field_p, dtype=np.float64), np.asarray(field_t, dtype=np.float64)
        )
        with jax.enable_x64(True):
            k_ps = mixed_condition_number(
                per_sample_relative_l2, field_p.astype(jnp.float64), field_t.astype(jnp.float64)
            )
            k_rel = mixed_condition_number(
                relative_l2_error, field_p.astype(jnp.float64), field_t.astype(jnp.float64)
            )
        assert_forward_error(got_ps, expected_ps, condition=k_ps, what="4096-col 5e17 per_sample")
        assert_forward_error(
            val_rel, float(np.mean(expected_ps)), condition=k_rel, what="4096-col 5e17 rel_l2"
        )

    def test_ranked_probability_score_1d_scalar_and_batched_shapes(self) -> None:
        probs_1d = jnp.array([0.1, 0.6, 0.2, 0.1], dtype=jnp.float32)
        target_0d = jnp.asarray(1, dtype=jnp.int32)
        got_1d = ranked_probability_score(probs_1d, target_0d)
        got_1d_none = ranked_probability_score(probs_1d, target_0d, reduction="none")
        assert got_1d.shape == ()
        assert got_1d_none.shape == ()
        expected_1d = float(
            _np_rps_per_sample(
                np.asarray(probs_1d[None, :], dtype=np.float64),
                np.array([1], dtype=np.int64),
            )[0]
        )
        with jax.enable_x64(True):
            k_1d = mixed_condition_number(
                lambda p: ranked_probability_score(p, target_0d), probs_1d.astype(jnp.float64)
            )
        assert_forward_error(got_1d, expected_1d, condition=k_1d, what="1D+scalar RPS")
        assert_forward_error(got_1d_none, expected_1d, condition=k_1d, what="1D+scalar RPS none")

        rng = np.random.default_rng(8201)
        logits_3d = rng.standard_normal((3, 4, 5))
        exp_3d = np.exp(logits_3d - logits_3d.max(axis=-1, keepdims=True))
        probs_3d = jnp.asarray(exp_3d / exp_3d.sum(axis=-1, keepdims=True), dtype=jnp.float32)
        targets_2d = jnp.asarray(rng.integers(0, 5, size=(3, 4)), dtype=jnp.int32)
        mask_2d = jnp.asarray(np.arange(12).reshape(3, 4) % 3 != 0)
        weights_2d = jnp.asarray(rng.uniform(0.4, 2.0, size=(3, 4)), dtype=jnp.float32)

        got_3d_none = ranked_probability_score(
            probs_3d, targets_2d, mask=mask_2d, weights=weights_2d, reduction="none"
        )
        assert got_3d_none.shape == (3, 4)
        got_3d = ranked_probability_score(probs_3d, targets_2d, mask=mask_2d, weights=weights_2d)
        per_s_flat = _np_rps_per_sample(
            np.asarray(probs_3d.reshape(-1, 5), dtype=np.float64),
            np.asarray(targets_2d.reshape(-1), dtype=np.int64),
        )
        w_eff = np.where(np.asarray(mask_2d), np.asarray(weights_2d, dtype=np.float64), 0.0)
        expected_3d = float(np.sum(w_eff.reshape(-1) * per_s_flat) / np.sum(w_eff))
        with jax.enable_x64(True):
            k_3d = mixed_condition_number(
                lambda p, w: ranked_probability_score(p, targets_2d, mask=mask_2d, weights=w),
                probs_3d.astype(jnp.float64),
                weights_2d.astype(jnp.float64),
            )
        assert_forward_error(got_3d, expected_3d, condition=k_3d, what="3D batched weighted RPS")

        with pytest.raises(ValueError, match="must be per sample"):
            ranked_probability_score(
                probs_3d, targets_2d, weights=jnp.ones((3, 4, 5), dtype=jnp.float32)
            )

    def test_flax_nnx_value_and_grad_step_with_weighted_fair_crps(self) -> None:
        class _EnsembleForecaster(nnx.Module):
            def __init__(self, in_features: int, n_members: int, *, rngs: nnx.Rngs) -> None:
                self.proj = nnx.Linear(in_features, n_members, rngs=rngs)

            def __call__(self, x: jax.Array) -> jax.Array:
                return self.proj(x)

        rng = np.random.default_rng(77)
        x = jnp.asarray(rng.standard_normal((24, 4)), dtype=jnp.float32)
        y = jnp.asarray(x[:, 0] * 1.5 - 0.4 * x[:, 1], dtype=jnp.float32)
        weights = jnp.asarray(rng.uniform(0.5, 2.0, size=24), dtype=jnp.float32).at[1].set(0.0)
        mask = jnp.asarray(np.arange(24) % 6 != 0)
        # Row 0 is masked out (mask[0] == False) and row 1 carries zero weight; both targets are NaN.
        y_masked = y.at[0].set(jnp.nan).at[1].set(jnp.nan)

        model = _EnsembleForecaster(4, 5, rngs=nnx.Rngs(0))

        @nnx.jit
        def loss_and_grad(m: _EnsembleForecaster) -> tuple[jax.Array, nnx.State]:
            return nnx.value_and_grad(
                lambda mod: fair_crps(mod(x), y_masked, mask=mask, weights=weights)
            )(m)

        loss_before, grads = loss_and_grad(model)
        assert bool(jnp.isfinite(loss_before))
        for leaf in jax.tree.leaves(grads):
            assert bool(jnp.all(jnp.isfinite(leaf)))
        updated_params = jax.tree.map(lambda p, g: p - 0.2 * g, nnx.state(model, nnx.Param), grads)
        nnx.update(model, updated_params)
        loss_after, _ = loss_and_grad(model)
        assert float(loss_after) < float(loss_before)
