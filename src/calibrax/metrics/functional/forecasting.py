"""Probabilistic forecast verification for ensemble and distributional predictions.

Every function is a pure ``jax.numpy`` computation and traces under ``jax.jit``,
``jax.grad`` and ``jax.vmap``. Scoring rules return the mean over samples, like the
rest of the Tier 0 surface; the histograms return bin counts.

References:
    * Gneiting & Raftery 2007, "Strictly proper scoring rules, prediction, and
      estimation" (JASA): CRPS, energy score, ranked probability score.
    * Ferro 2014, "Fair scores for ensemble forecasts": the finite-ensemble
      bias-corrected CRPS.
    * Hamill 2001, "Interpretation of rank histograms".
    * Fortin et al. 2014, "Why should ensemble spread match the RMSE of the ensemble
      mean?": the unbiased spread-skill ratio.
    * Diebold, Gunther & Tay 1998: the probability integral transform histogram.
    * Epstein 1969 and Murphy 1971: ranked probability score and skill score.
    * Murphy 1973: the reliability component of the Brier decomposition.
    * Ferro, Richardson & Weigel 2008: the fair ensemble ranked probability score.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.stats.norm import cdf as _norm_cdf
from jax.typing import ArrayLike

from calibrax.metrics._utils import (
    _per_sample_pow2_divisor,
    _prepare_arrays,
    _prepare_ensemble_arrays,
    _prepare_multivariate_ensemble_arrays,
    _promote_working_float,
    reduce_values,
    safe_norm,
    safe_root,
    sample_weights,
    sanitize_sample_inputs,
)


def fair_crps(  # noqa: DOC502  # raised by _prepare_ensemble_arrays, sanitize_sample_inputs, reduce_values
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> jax.Array:
    """Fair (finite-ensemble bias-corrected) CRPS per Ferro 2014.

    Replaces the ``1/M^2`` averaging of the pairwise spread in the empirical CRPS
    with the unbiased ``1/(M(M-1))`` estimator, so the score no longer shrinks
    with the ensemble size; it recovers the population CRPS as ``M`` grows.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: (-inf, inf); the unbiased spread can exceed the error term.
        Proper scoring rule for probabilistic forecasts.

    Args:
        predictions: Forecast ensemble with shape ``(n_samples, n_members)``.
        targets: Observed targets with shape ``(n_samples,)``.
        mask: Samples to keep (boolean, shape ``(n_samples,)`` or scalar), or
            ``None`` for all samples.
        weights: Per-sample weights (shape ``(n_samples,)`` or scalar), or
            ``None`` for unit weights.
        reduction: One of ``"none"``, ``"mean"``, ``"sum"``, ``"batch_sum"``.

    Returns:
        Reduced fair CRPS as a scalar JAX array, or per-sample values when
        ``reduction="none"``.

    Raises:
        ValueError: If inputs do not have compatible ensemble forecast shapes,
            ``mask`` / ``weights`` are not per sample, or ``reduction`` is invalid.
    """
    pred, target = _prepare_ensemble_arrays(predictions, targets)
    pred, target = sanitize_sample_inputs(pred, target, mask=mask, weights=weights)
    n_members = pred.shape[1]
    forecast_error = jnp.mean(jnp.abs(pred - target[:, None]), axis=1)
    pairwise = jnp.abs(pred[:, :, None] - pred[:, None, :])
    spread = jnp.sum(pairwise, axis=(1, 2)) / (n_members * (n_members - 1))
    return reduce_values(
        forecast_error - 0.5 * spread, mask=mask, weights=weights, reduction=reduction
    )


def energy_score(  # noqa: DOC502  # raised by _prepare_multivariate_ensemble_arrays, sanitize_sample_inputs, reduce_values
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> jax.Array:
    """Energy score of a multivariate ensemble forecast (Gneiting & Raftery 2007).

    ``ES = mean_i ||X_i - y|| - 0.5 * mean_{i,j} ||X_i - X_j||`` with the Euclidean
    norm, averaged over samples. Reduces to the empirical CRPS for one output.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        Proper scoring rule for multivariate probabilistic forecasts.

    Args:
        predictions: Ensemble with shape ``(n_samples, n_members, n_outputs)``.
        targets: Observed targets with shape ``(n_samples, n_outputs)``.
        mask: Samples to keep (boolean, shape ``(n_samples,)`` or scalar), or
            ``None`` for all samples.
        weights: Per-sample weights (shape ``(n_samples,)`` or scalar), or
            ``None`` for unit weights.
        reduction: One of ``"none"``, ``"mean"``, ``"sum"``, ``"batch_sum"``.

    Returns:
        Reduced energy score as a scalar JAX array, or per-sample values when
        ``reduction="none"``.

    Raises:
        ValueError: If inputs do not have compatible multivariate ensemble shapes,
            ``mask`` / ``weights`` are not per sample, or ``reduction`` is invalid.
    """
    pred, target = _prepare_multivariate_ensemble_arrays(predictions, targets)
    pred, target = sanitize_sample_inputs(pred, target, mask=mask, weights=weights)
    divisor = _per_sample_pow2_divisor(pred, target)
    pred_s = pred / divisor[:, None, None]
    target_s = target / divisor[:, None]
    forecast_error = jnp.mean(safe_norm(pred_s - target_s[:, None, :], axis=-1), axis=1)
    # Each member's distance to itself is 0, so a bare norm made the gradient NaN everywhere.
    pairwise = safe_norm(pred_s[:, :, None, :] - pred_s[:, None, :, :], axis=-1)
    return reduce_values(
        divisor * (forecast_error - 0.5 * jnp.mean(pairwise, axis=(1, 2))),
        mask=mask,
        weights=weights,
        reduction=reduction,
    )


def rank_histogram(predictions: ArrayLike, targets: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_ensemble_arrays
    """Rank histogram of the targets within their ensembles (Hamill 2001).

    For each target, the rank is the number of ensemble members strictly below it,
    so a calibrated ensemble spreads the counts evenly over ``n_members + 1`` bins.

    Note:
        Returns bin counts, not a scalar, so it is not a registered metric.

    Args:
        predictions: Forecast ensemble with shape ``(n_samples, n_members)``.
        targets: Observed targets with shape ``(n_samples,)``.

    Returns:
        Integer counts with shape ``(n_members + 1,)``.

    Raises:
        ValueError: If inputs do not have compatible ensemble forecast shapes.
    """
    pred, target = _prepare_ensemble_arrays(predictions, targets)
    ranks = jnp.sum((pred < target[:, None]).astype(jnp.int32), axis=1)
    return jnp.bincount(ranks, length=pred.shape[1] + 1)


def spread_skill_ratio(  # noqa: DOC502  # raised by _prepare_ensemble_arrays, sanitize_sample_inputs
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> jax.Array:
    """Unbiased spread-skill ratio (Fortin et al. 2014).

    The root mean unbiased ensemble variance over the bias-corrected RMSE of the
    ensemble mean, ``sqrt(mean(Var(X, ddof=1)) / mean((mean(X) - y)^2 - Var/M))``,
    the estimators WeatherBenchX calls ``EnsembleRootMeanVariance`` and
    ``UnbiasedEnsembleMeanSquaredError``.

    No ``reduction`` parameter, matching :func:`r_squared`: this is a ratio of two
    weighted means over the sample rather than a reduction of per-sample scores. When
    every kept ensemble has zero spread (``mean_var == 0``) while ``unbiased_mse > 0``,
    the deterministic ensemble has ratio ``0.0`` and ``d(Var)/dp == 0`` at identical
    members, so :func:`~calibrax.metrics._utils.safe_root` assigns the zero subgradient
    at the origin across both unweighted and weighted paths instead of ``0 * inf = NaN``.

    Note:
        Direction: NEUTRAL; 1.0 is calibrated dispersion, below 1 is
        under-dispersed, above 1 over-dispersed.
        Range: [0, inf), or ``nan`` when the bias-corrected error is not positive
        or when ``mask`` / ``weights`` select no samples.

    Args:
        predictions: Forecast ensemble with shape ``(n_samples, n_members)``.
        targets: Observed targets with shape ``(n_samples,)``.
        mask: Samples to keep (boolean, shape ``(n_samples,)`` or scalar), or
            ``None`` for all samples.
        weights: Per-sample weights (shape ``(n_samples,)`` or scalar), or
            ``None`` for unit weights.

    Returns:
        Scalar ratio as a JAX array, or ``NaN`` for an empty selection or
        non-positive unbiased MSE.

    Raises:
        ValueError: If inputs do not have compatible ensemble forecast shapes or
            ``mask`` / ``weights`` are not per sample.
    """
    pred, target = _prepare_ensemble_arrays(predictions, targets)
    n_members = pred.shape[1]
    if mask is None and weights is None:
        per_sample_variance = jnp.var(pred, axis=1, ddof=1)
        squared_error = (jnp.mean(pred, axis=1) - target) ** 2
        mean_var = jnp.mean(per_sample_variance)
        unbiased_mse = jnp.mean(squared_error - per_sample_variance / n_members)
        zero = jnp.zeros((), dtype=pred.dtype)
        one = jnp.ones((), dtype=pred.dtype)
        nan = jnp.asarray(jnp.nan, dtype=pred.dtype)
        valid = unbiased_mse > zero
    else:
        raw_w = None if weights is None else jnp.asarray(weights)
        pred, target = sanitize_sample_inputs(pred, target, mask=mask, weights=raw_w)
        per_sample_variance = jnp.var(pred, axis=1, ddof=1)
        squared_error = (jnp.mean(pred, axis=1) - target) ** 2
        if raw_w is None:
            w = sample_weights(mask, None, (pred.shape[0],), dtype=pred.dtype)
        else:
            _, promoted_w = _promote_working_float(pred, raw_w)
            w = sample_weights(mask, promoted_w, (pred.shape[0],), dtype=promoted_w.dtype)
        zero = jnp.zeros((), dtype=w.dtype)
        one = jnp.ones((), dtype=w.dtype)
        nan = jnp.asarray(jnp.nan, dtype=w.dtype)
        w_sum = jnp.sum(w)
        safe_w_sum = jnp.where(w_sum > zero, w_sum, one)
        mean_var = jnp.sum(w * per_sample_variance) / safe_w_sum
        unbiased_mse = jnp.sum(w * (squared_error - per_sample_variance / n_members)) / safe_w_sum
        valid = (w_sum > zero) & (unbiased_mse > zero)
    safe_denom = jnp.where(valid, unbiased_mse, one)
    safe_ratio = jnp.where(valid, jnp.maximum(mean_var, zero) / safe_denom, zero)
    return jnp.where(valid, safe_root(safe_ratio), nan)


def pit_histogram(  # noqa: DOC502  # raised by _prepare_arrays
    means: ArrayLike, variances: ArrayLike, targets: ArrayLike, *, num_bins: int = 10
) -> jax.Array:
    """Histogram of probability integral transform values under a Gaussian predictive.

    Bins ``F(y | mean, sqrt(variance))`` into ``num_bins`` equal-width bins over
    ``[0, 1]``; a calibrated predictive distribution gives a flat histogram.

    Note:
        Returns bin counts, not a scalar, so it is not a registered metric.

    Args:
        means: Predictive means with shape ``(n_samples,)``.
        variances: Predictive variances, same shape, strictly positive.
        targets: Observed values, same shape.
        num_bins: Number of equal-width bins over ``[0, 1]``.

    Returns:
        Integer counts with shape ``(num_bins,)``.

    Raises:
        ValueError: If the shapes do not match.
    """
    mean, target = _prepare_arrays(means, targets)
    variance, _ = _prepare_arrays(variances, targets)
    pit_values = _norm_cdf(target, loc=mean, scale=jnp.sqrt(variance))
    bin_index = jnp.minimum((pit_values * num_bins).astype(jnp.int32), num_bins - 1)
    return jnp.bincount(bin_index.reshape(-1), length=num_bins)


def ranked_probability_score(
    probabilities: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> jax.Array:
    """Ranked probability score for ordered categories (Epstein 1969).

    ``RPS = sum_k (F_k - O_k)^2`` where ``F_k`` is the cumulative predicted
    probability through class ``k`` and ``O_k`` the cumulative observation, averaged
    over leading sample dimensions.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, num_classes - 1].
        Proper scoring rule for ordinal categorical forecasts.

    Args:
        probabilities: Per-class probabilities with shape ``(*batch_shape, n_classes)``
            (including 1-D ``(n_classes,)`` paired with a scalar target or 2-D
            ``(n_samples, n_classes)``).
        targets: Integer class indices with shape ``(*batch_shape)`` (or scalar when
            ``batch_shape == (1,)``).
        mask: Samples to keep (boolean, shape ``(*batch_shape)`` or scalar), or
            ``None`` for all samples.
        weights: Per-sample weights (shape ``(*batch_shape)`` or scalar), or
            ``None`` for unit weights.
        reduction: One of ``"none"``, ``"mean"``, ``"sum"``, ``"batch_sum"``.

    Returns:
        Reduced RPS as a scalar JAX array, or per-sample values of shape
        ``(*batch_shape)`` when ``reduction="none"``.

    Raises:
        ValueError: If ``probabilities`` is 0-D or empty on its class axis, ``targets``
            does not match ``probabilities.shape[:-1]``, ``mask`` / ``weights`` are not
            per sample, or ``reduction`` is invalid.
    """
    (probs,) = _promote_working_float(jnp.asarray(probabilities))
    target = jnp.asarray(targets, dtype=jnp.int32)
    if probs.ndim < 1 or probs.shape[-1] < 1:
        msg = (
            "probabilities must have shape (..., n_classes) with n_classes >= 1, "
            f"got shape {probs.shape}"
        )
        raise ValueError(msg)
    batch_shape = probs.shape[:-1]
    if target.ndim == 0 and batch_shape == (1,):
        target = target[None]
    if target.shape != batch_shape:
        msg = (
            f"targets must have shape {batch_shape} matching probabilities.shape[:-1], "
            f"got shape {target.shape}"
        )
        raise ValueError(msg)
    one_hot = jax.nn.one_hot(target, probs.shape[-1], dtype=probs.dtype)
    probs, one_hot = sanitize_sample_inputs(
        probs,
        one_hot,
        mask=mask,
        weights=weights,
        sample_shape=batch_shape,
    )
    cumulative_probs = jnp.cumsum(probs, axis=-1)
    cumulative_obs = jnp.cumsum(one_hot, axis=-1)
    per_sample = jnp.sum((cumulative_probs - cumulative_obs) ** 2, axis=-1)
    return reduce_values(per_sample, mask=mask, weights=weights, reduction=reduction)


def event_reliability(  # noqa: DOC502  # raised by _prepare_arrays
    probabilities: ArrayLike, events: ArrayLike, *, num_bins: int = 10
) -> jax.Array:
    """Reliability component of the Brier decomposition (Murphy 1973).

    ``REL = (1/n) sum_k n_k (f_k - o_k)^2`` over ``num_bins`` equal-width bins of
    the forecast probability, where ``f_k`` is the mean forecast and ``o_k`` the
    observed event frequency in bin ``k``.

    Note:
        Direction: LOWER (0.0 = perfectly reliable).
        Range: [0, 1].

    Args:
        probabilities: Forecast event probabilities in ``[0, 1]``, shape ``(n,)``.
        events: Observed binary indicators, same shape.
        num_bins: Number of equal-width bins over ``[0, 1]``.

    Returns:
        Scalar reliability as a JAX array.

    Raises:
        ValueError: If the shapes do not match.
    """
    probs, observed = _prepare_arrays(probabilities, events)
    probs = probs.reshape(-1)
    observed = observed.reshape(-1).astype(probs.dtype)
    bin_index = jnp.minimum((probs * num_bins).astype(jnp.int32), num_bins - 1)
    one_hot = jax.nn.one_hot(bin_index, num_bins)
    counts = jnp.sum(one_hot, axis=0)
    safe_counts = jnp.maximum(counts, 1.0)
    mean_probs = jnp.sum(one_hot * probs[:, None], axis=0) / safe_counts
    mean_events = jnp.sum(one_hot * observed[:, None], axis=0) / safe_counts
    return jnp.sum(counts * (mean_probs - mean_events) ** 2) / probs.shape[0]


def ensemble_ranked_probability_score(  # noqa: DOC502  # raised by _prepare_ensemble_arrays, sanitize_sample_inputs, reduce_values
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    thresholds: ArrayLike,
    fair: bool = True,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> jax.Array:
    """Ranked probability score of a continuous ensemble at fixed thresholds.

    The empirical CDF of the ensemble and the step CDF of the target are compared
    at each threshold and the squared gaps summed. With ``fair=True`` the
    Ferro, Richardson & Weigel 2008 correction ``Var(F_k, ddof=1) / M`` is
    subtracted per threshold, so the expected score does not depend on the
    ensemble size.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, num_thresholds] for the biased form; the fair form can be
        slightly negative.

    Args:
        predictions: Forecast ensemble with shape ``(n_samples, n_members)``.
        targets: Observed targets with shape ``(n_samples,)``.
        thresholds: Increasing threshold values with shape ``(num_thresholds,)``.
        fair: Apply the finite-ensemble debiasing.
        mask: Samples to keep (boolean, shape ``(n_samples,)`` or scalar), or
            ``None`` for all samples.
        weights: Per-sample weights (shape ``(n_samples,)`` or scalar), or
            ``None`` for unit weights.
        reduction: One of ``"none"``, ``"mean"``, ``"sum"``, ``"batch_sum"``.

    Returns:
        Reduced RPS as a scalar JAX array, or per-sample values when
        ``reduction="none"``.

    Raises:
        ValueError: If inputs do not have compatible ensemble forecast shapes,
            ``mask`` / ``weights`` are not per sample, or ``reduction`` is invalid.
    """
    pred, target = _prepare_ensemble_arrays(predictions, targets)
    pred, target, levels = _promote_working_float(pred, target, jnp.asarray(thresholds))
    pred, target = sanitize_sample_inputs(
        pred,
        target,
        mask=mask,
        weights=weights,
    )
    below = (pred[:, :, None] <= levels[None, None, :]).astype(pred.dtype)
    predicted_cdf = jnp.mean(below, axis=1)
    target_cdf = (target[:, None] <= levels[None, :]).astype(pred.dtype)
    squared_gap = (predicted_cdf - target_cdf) ** 2
    if fair:
        squared_gap = squared_gap - jnp.var(below, axis=1, ddof=1) / pred.shape[1]
    return reduce_values(
        jnp.sum(squared_gap, axis=-1), mask=mask, weights=weights, reduction=reduction
    )


def ranked_probability_skill_score(rps: ArrayLike, rps_reference: ArrayLike) -> jax.Array:
    """Ranked probability skill score against a reference forecast (Murphy 1971).

    ``RPSS = 1 - RPS / RPS_reference``, elementwise over broadcastable inputs.

    Note:
        Direction: HIGHER (1.0 = perfect; 0.0 = no better than the reference).
        Range: (-inf, 1].

    Args:
        rps: Ranked probability score of the forecast.
        rps_reference: Ranked probability score of the reference, for example
            climatology.

    Returns:
        Skill score with the broadcast shape of the inputs.
    """
    return 1.0 - jnp.asarray(rps) / jnp.asarray(rps_reference)
