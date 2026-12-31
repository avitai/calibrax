"""Regression metrics for benchmark result comparison.

Pure functions for computing standard regression metrics between predictions
and targets. All functions accept JAX arrays and return scalar values.

Includes 16 metrics: MSE, MAE, RMSE, mean error, R-squared, adjusted R-squared,
MAPE, relative error, explained variance, max error, Huber loss, Charbonnier
loss, quantile loss, log-cosh loss, SMAPE, and CRPS.

R-squared and its adjusted form sit together because they are one quantity: both read
:func:`calibrax.metrics._utils.coefficient_of_determination`, and the adjusted form only
applies a degrees-of-freedom penalty on top.

The losses (MSE, MAE, Huber, Charbonnier, relative L2) take keyword-only
``mask``, ``weights``, ``reduction`` and ``axis``, reduced by
``calibrax.metrics._utils.reduce_values``, so a masked or weighted evaluation
means the same thing in every one of them.
"""

from __future__ import annotations

import math
from typing import Final

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from substrax.math import as_bool_mask, pow2_divisor
from substrax.solver import nan_when_false

from calibrax.metrics._utils import (
    _EPSILON,
    _prepare_arrays,
    _prepare_ensemble_arrays,
    _promote_working_float,
    _scaled_centered,
    coefficient_of_determination,
    excluded_difference,
    reduce_values,
    relative_l2_norm_ratio,
    safe_divide,
    safe_root,
    sample_keep_mask,
    sample_weights,
    substitute_excluded,
)
from calibrax.metrics.functional._crps import per_sample_crps


#: Default smoothing constant for :func:`charbonnier_loss`, and the loss at zero error.
#: Named rather than inlined because the fused regression suite in
#: ``calibrax.metrics._registrations.calculate`` recomputes this metric at its defaults, and a
#: second literal there would be a default that could drift away from this one unnoticed.
CHARBONNIER_EPSILON: Final = 1e-3

#: Default exponent for :func:`charbonnier_loss`. One gives a smoothed L1.
CHARBONNIER_ALPHA: Final = 1.0

#: Default error magnitude at which :func:`huber_loss` turns from quadratic to linear.
HUBER_DELTA: Final = 1.0

#: Default quantile for :func:`quantile_loss`. One half makes it half the mean absolute
#: error, which is why the fused suite's old inline copy could use a single coefficient for
#: both branches and still agree: at this level, and only at this level, ``q == 1 - q``.
QUANTILE_LEVEL: Final = 0.5


def _huber_elementwise(
    squared_error: jax.Array, absolute_error: jax.Array, delta: float
) -> jax.Array:
    """Per-element Huber loss, from residual pieces the caller already has.

    Quadratic below ``delta`` and linear above it, joined so the value and the first
    derivative are continuous at the knee: ``0.5 * e^2`` against
    ``delta * (|e| - 0.5 * delta)``.

    Exists so that :func:`huber_loss` and the fused regression suite in
    ``calibrax.metrics._registrations.calculate`` share one expression. Both already compute
    the squared and absolute residual for other metrics, so taking them as arguments costs
    the fused path nothing.

    **The linear branch must keep its ``delta`` factor.** Written ``|e| - 0.5`` it is
    correct at ``delta == 1.0`` and wrong everywhere else, which is what the fused suite
    had: a collapsed form that agreed with this function only at the default. A test drives
    this kernel at several deltas, because agreement at the default alone cannot tell a
    shared formula from a coincidence.

    Args:
        squared_error: ``e ** 2``, elementwise.
        absolute_error: ``abs(e)``, elementwise.
        delta: Error magnitude at which the loss turns from quadratic to linear.

    Returns:
        The per-element loss, unreduced.
    """
    return jnp.where(
        absolute_error <= delta,
        0.5 * squared_error,
        delta * (absolute_error - 0.5 * delta),
    )


def _quantile_elementwise(prediction_error: jax.Array, quantile: float) -> jax.Array:
    """Per-element quantile (pinball) loss, in terms of ``predictions - targets``.

    Penalises the two directions of error by ``quantile`` and ``1 - quantile``, so the
    minimiser is the requested quantile of the target distribution rather than its mean.

    Takes ``predictions - targets`` rather than the residual ``targets - predictions``
    because every other metric in the fused suite is written on that difference, and the
    suite binds it once. The two forms are the same loss: with ``r = -pe``,
    ``q * r`` is ``-q * pe`` and ``(q - 1) * r`` is ``(1 - q) * pe``.

    **The two branches must carry different coefficients.** A single ``0.5`` for both is
    correct at ``quantile == 0.5`` and wrong elsewhere, since that is the one level where
    ``q == 1 - q``. A test drives this kernel away from one half for that reason.

    Args:
        prediction_error: ``predictions - targets``, elementwise.
        quantile: Quantile level in ``(0, 1)``.

    Returns:
        The per-element loss, unreduced.
    """
    return jnp.where(
        prediction_error <= 0.0,
        -quantile * prediction_error,
        (1.0 - quantile) * prediction_error,
    )


def mse(  # noqa: DOC502  # raised by _prepare_arrays
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
    axis: int | tuple[int, ...] | None = None,
) -> jax.Array:
    """Mean squared error.

    Computes the average of squared differences between predictions and
    targets: ``mean((predictions - targets)^2)``.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        Not a true metric -- violates the triangle inequality.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.
        mask: Elements to keep (boolean, broadcastable), or ``None`` for all.
        weights: Element weights (broadcastable), or ``None`` for unit weights.
        reduction: ``"none"``, ``"mean"``, ``"sum"`` or ``"batch_sum"``.
        axis: Axis or axes for ``"mean"`` and ``"sum"``.

    Returns:
        Mean squared error as a scalar value, or the reduced values.

    Raises:
        ValueError: If shapes do not match.
    """
    p, t = _prepare_arrays(predictions, targets)
    diff = excluded_difference(p, t, mask=mask, weights=weights)
    return reduce_values(diff**2, mask=mask, weights=weights, reduction=reduction, axis=axis)


def mae(  # noqa: DOC502  # raised by _prepare_arrays
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
    axis: int | tuple[int, ...] | None = None,
) -> jax.Array:
    """Mean absolute error.

    Computes the average of absolute differences between predictions and
    targets: ``mean(|predictions - targets|)``.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        True metric -- satisfies identity, symmetry, and triangle inequality.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.
        mask: Elements to keep (boolean, broadcastable), or ``None`` for all.
        weights: Element weights (broadcastable), or ``None`` for unit weights.
        reduction: ``"none"``, ``"mean"``, ``"sum"`` or ``"batch_sum"``.
        axis: Axis or axes for ``"mean"`` and ``"sum"``.

    Returns:
        Mean absolute error as a scalar value, or the reduced values.

    Raises:
        ValueError: If shapes do not match.
    """
    p, t = _prepare_arrays(predictions, targets)
    diff = excluded_difference(p, t, mask=mask, weights=weights)
    return reduce_values(jnp.abs(diff), mask=mask, weights=weights, reduction=reduction, axis=axis)


def mean_error(  # noqa: DOC502  # raised by _prepare_arrays
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> jax.Array:
    """Mean signed prediction error (bias).

    Computes the signed average residual ``mean(predictions - targets)``. Positive
    values indicate systematic over-prediction, negative values systematic
    under-prediction, and ``0.0`` zero net bias.

    Note:
        Direction: INFO (0.0 = unbiased; signed deviation rather than a monotone objective).
        Range: (-inf, inf). ``NaN`` for an empty selection (zero-length inputs, an
        all-false ``mask``, or ``weights`` summing to zero or less).
        Not a true metric -- signed and anti-symmetric
        (``mean_error(p, t) == -mean_error(t, p)``).

    Args:
        predictions: Predicted values.
        targets: Ground truth values.
        mask: Elements to keep (boolean, broadcastable), or ``None`` for all.
        weights: Element weights (broadcastable), or ``None`` for unit weights.

    Returns:
        Mean signed error as a scalar JAX array, or ``NaN`` when no observations are selected.

    Raises:
        ValueError: If shapes do not match.
    """
    p, t = _prepare_arrays(predictions, targets)
    if mask is None and weights is None:
        return jnp.mean(p - t)
    diff = excluded_difference(p, t, mask=mask, weights=weights)
    w = sample_weights(mask, weights, p.shape)
    total_weight = jnp.sum(w)
    has_sample = total_weight > 0.0
    safe_total = jnp.where(has_sample, total_weight, jnp.ones_like(total_weight))
    return nan_when_false(has_sample, jnp.sum(w * diff) / safe_total)


def rmse(
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
    axis: int | tuple[int, ...] | None = None,
) -> jax.Array:
    """Root mean squared error.

    The root of the mean squared error over ``axis`` (every element when ``None``), after the
    mask and weights, as in ``mse``: ``sqrt(sum(w * (p - t)^2) / sum(w))``. ``reduction`` then
    combines the roots left over the remaining axes: ``"none"`` returns them, ``"mean"``
    averages them, ``"sum"`` adds them. Without an ``axis`` there is one root, which every
    reduction returns. The derivative at a perfect prediction is 0, not NaN.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        True metric -- satisfies identity, symmetry, and triangle inequality.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.
        mask: Elements to keep (boolean, broadcastable), or ``None`` for all.
        weights: Element weights (broadcastable), or ``None`` for unit weights.
        reduction: ``"none"``, ``"mean"`` or ``"sum"`` over the roots.
        axis: Axis or axes the mean under the root runs over.

    Returns:
        Root mean squared error as a scalar value, or the roots reduced.

    Raises:
        ValueError: If shapes do not match, or ``reduction`` is ``"batch_sum"``, which has no
            meaning for a root of a mean.
    """
    if reduction == "batch_sum":
        msg = "rmse takes reduction 'none', 'mean' or 'sum'; 'batch_sum' has no root of a mean"
        raise ValueError(msg)
    roots = safe_root(mse(predictions, targets, mask=mask, weights=weights, axis=axis))
    return reduce_values(roots, reduction=reduction)


def r_squared(  # noqa: DOC502  # raised by _prepare_arrays
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> jax.Array:
    """Coefficient of determination (R-squared).

    Computes ``1 - SS_res / SS_tot`` where SS_res is the residual sum of
    squares and SS_tot is the total sum of squares.

    With ``weights``, both sums are weighted **and the mean inside SS_tot is the weighted
    mean of the targets**. That second part is the one a weighted implementation usually
    gets wrong: weighting the sums while centring on the unweighted mean gives a different
    number, and the result disagrees with every reference implementation. Checked against
    ``sklearn.metrics.r2_score(sample_weight=...)``.

    No ``reduction`` or ``axis``, unlike the error metrics in this module: R-squared is a
    ratio of two reductions over the whole sample, so there is no per-element value for
    ``reduction="none"`` to return and no axis to reduce along that leaves the statistic
    meaning what it means.

    Note:
        Direction: HIGHER (1.0 = perfect fit, 0.0 = mean predictor).
        Range: (-inf, 1]. ``NaN`` with exact zero gradient when ``targets`` is
        constant (or the selection is empty), differing deliberately from
        ``scikit-learn``'s default which returns ``0.0`` or ``1.0``.
        Not a true metric -- not a distance function.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.
        mask: Elements to keep (boolean, broadcastable), or ``None`` for all.
        weights: Element weights (broadcastable), or ``None`` for unit weights.

    Returns:
        R-squared value as a scalar value. Values near 1.0 indicate good fit; ``NaN`` for
        a selection with no members (an all-false ``mask`` or ``weights`` summing to zero).

    Raises:
        ValueError: If shapes do not match.
    """
    p, t = _prepare_arrays(predictions, targets)
    return coefficient_of_determination(p, t, mask=mask, weights=weights)


def r_squared_adjusted(  # noqa: DOC502  # raised by _prepare_arrays
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    num_predictors: int,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> jax.Array:
    """Adjusted R-squared.

    ``1 - (1-R^2)(n-1)/(n-p-1)`` where p is number of predictors.
    Penalizes adding predictors that don't improve fit.

    The R-squared term comes from
    :func:`calibrax.metrics._utils.coefficient_of_determination`, the same function
    :func:`calibrax.metrics.functional.regression.r_squared` uses, so the two cannot
    drift apart.

    **A mask changes ``n``; weights do not.** A masked element is not an observation, so
    it leaves the sample and the degrees-of-freedom correction shrinks with it. A weight
    scales an observation that is still there, which is how ``statsmodels`` treats it:
    ``WLS.nobs`` is ``float(self.wexog.shape[0])``, the observation count -- measured on
    statsmodels 0.15.0, a 40-point WLS fit whose weights summed to 25.21 reports
    ``nobs == 40.0``. Taking ``sum(weights)`` as an
    effective sample size instead would make the penalty depend on the scale of the
    weights, so that doubling every weight changed the answer.

    Note:
        Direction: HIGHER (1.0 = perfect fit).
        Range: (-inf, 1]. ``NaN`` where the statistic is undefined: without a
        residual degree of freedom, meaning ``n <= num_predictors + 1``, where the
        correction divides by zero or less, and for a selection with no members --
        an all-false ``mask`` or ``weights`` that sum to zero.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.
        num_predictors: Number of predictors in the model.
        mask: Elements to keep (boolean, broadcastable), or ``None`` for all. Reduces
            ``n``, because an excluded element is not an observation.
        weights: Element weights (broadcastable), or ``None`` for unit weights. Do not
            change ``n``.

    Returns:
        Adjusted R-squared as a scalar value.

    Raises:
        ValueError: If ``predictions`` and ``targets`` do not have the same shape.
    """
    # The same preamble `r_squared` uses, so the two forms of one quantity refuse the same
    # shapes. `(n, 1)` against `(n,)` broadcasts to `(n, n)`, pairing every prediction with
    # every target, and nothing downstream can tell that from a vector comparison.
    p_arr, t_arr = _prepare_arrays(predictions, targets)
    # Not raveled: the shared core handles any shape, and keeping the input's shape is what
    # lets `mask` and `weights` broadcast against it the way `reduce_values` documents.
    # `size` rather than `shape[0]`, since the sample is every element.
    # A Python int when there is no mask, so the usual path costs no reduction; a traced
    # count when there is one, which keeps the function traceable either way.
    r2 = coefficient_of_determination(p_arr, t_arr, mask=mask, weights=weights)
    n: int | jax.Array = (
        t_arr.size
        if mask is None
        else jnp.sum(_broadcast_bool_mask(mask, t_arr.shape)).astype(r2.dtype)
    )
    # Residual degrees of freedom. At or below zero the correction stops being a penalty
    # and inverts: a mask leaving `n <= num_predictors + 1` would return values above the
    # documented maximum of 1 (+19.66 at n=2, p=2) and, where the denominator is exactly
    # zero, divide by `_EPSILON` to reach about -5.9e8. The statistic is undefined there,
    # so it reads NaN, selected by `jnp.where` so a traced count from a mask keeps working
    # under jit and vmap and the finite branch keeps a finite gradient.
    #
    # Weights summing to zero need no test of their own here. `n` counts observations and a
    # zero weight leaves the observation in the sample, so `residual_dof` stays positive;
    # the core already reads NaN for that selection, and NaN passes through the correction.
    residual_dof = n - num_predictors - 1
    valid_dof = residual_dof > 0
    one = r2.dtype.type(1.0)
    safe_dof = jnp.where(valid_dof, jnp.asarray(residual_dof, dtype=r2.dtype), one)
    return nan_when_false(valid_dof, one - (one - r2) * (n - 1) / safe_dof)


def mape(predictions: ArrayLike, targets: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Mean absolute percentage error.

    Computes ``mean(|targets - predictions| / |targets|)``.

    Note:
        Direction: LOWER (0.0 = perfect, 1.0 = 100% error).
        Range: [0, inf).
        Not a true metric -- not symmetric in general and division by
        target magnitude breaks metric space axioms.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.

    Returns:
        MAPE as a scalar value (0.0 = perfect, 1.0 = 100% error).

    Raises:
        ValueError: If shapes do not match.
    """
    p, t = _prepare_arrays(predictions, targets)
    return jnp.mean(jnp.abs((t - p) / (jnp.abs(t) + _EPSILON)))


def relative_error(predictions: ArrayLike, targets: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Mean relative error (L2 norm ratio).

    Computes ``||predictions - targets||_2 / ||targets||_2`` by halving both
    inputs before differencing (avoiding overflow near ``finfo.max``) and
    evaluating the ratio via :func:`substrax.math.scaled_norm_ratio`, returning
    ``NaN`` with finite zero gradient when ``||targets||_2 == 0``. Narrow
    floating-point inputs (``float16``, ``bfloat16``) are promoted to ``float32``.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        Not a true metric -- normalization by target norm breaks
        the triangle inequality.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.

    Returns:
        Relative error as a scalar value, or ``NaN`` if ``targets`` has zero norm.

    Raises:
        ValueError: If shapes do not match.
    """
    p, t = _promote_working_float(*_prepare_arrays(predictions, targets))
    return relative_l2_norm_ratio(p, t)


def explained_variance(predictions: ArrayLike, targets: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Explained variance score.

    Computes ``1 - Var(targets - predictions) / Var(targets)`` via power-of-two
    scaling and corrected two-pass centering so the score is invariant under
    arbitrary amplitude scaling and constant offsets.

    Note:
        Direction: HIGHER (1.0 = perfect).
        Range: (-inf, 1]. ``NaN`` with exact zero gradient when ``targets`` is
        constant (zero variance), differing deliberately from ``scikit-learn``'s
        default which returns ``0.0`` or ``1.0``.
        Not a true metric -- not a distance function.
        Unlike R-squared, explained variance is invariant to constant bias
        in predictions.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.

    Returns:
        Explained variance as a scalar value, or ``NaN`` for constant targets.

    Raises:
        ValueError: If shapes do not match.
    """
    p, t = _promote_working_float(*_prepare_arrays(predictions, targets))
    dtype = t.dtype
    if t.size == 0:
        return jnp.array(jnp.nan, dtype=dtype)
    one = dtype.type(1.0)
    t_centered, _, t_divisor, t_const = _scaled_centered(t)
    inv_divisor = one / t_divisor
    diff_scaled = t * inv_divisor - p * inv_divisor
    diff_centered, _, _, _ = _scaled_centered(
        diff_scaled, divisor=one, is_constant=jnp.bool_(False)
    )
    res_var = jnp.mean(jnp.square(diff_centered))
    tgt_var = jnp.mean(jnp.square(t_centered))
    valid = (~t_const.reshape(())) & (tgt_var > dtype.type(0.0))
    safe_tgt_var = jnp.where(valid, tgt_var, one)
    return nan_when_false(valid, one - res_var / safe_tgt_var)


def max_error(predictions: ArrayLike, targets: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Maximum absolute error.

    Computes ``max(|prediction_i - target_i|)`` -- the worst-case error.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        Not a true metric on distributions (operates on individual errors,
        not on distribution distance).

    Args:
        predictions: Predicted values.
        targets: Ground truth values.

    Returns:
        Maximum absolute error as a scalar value.

    Raises:
        ValueError: If shapes do not match.
    """
    p, t = _prepare_arrays(predictions, targets)
    return jnp.max(jnp.abs(p - t))


def huber_loss(  # noqa: DOC502  # raised by _prepare_arrays
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    delta: float = HUBER_DELTA,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
    axis: int | tuple[int, ...] | None = None,
) -> jax.Array:
    """Huber loss (robust regression loss).

    Quadratic for small errors (``|e| <= delta``), linear for large errors.
    ``L = 0.5 * e^2`` if ``|e| <= delta``, else ``delta * (|e| - 0.5 * delta)``.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        Not a true metric.
        Degrades to 0.5 * MSE for small errors, to delta * MAE for large
        errors. More robust to outliers than MSE.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.
        delta: Threshold where loss transitions from quadratic to linear.
        mask: Elements to keep (boolean, broadcastable), or ``None`` for all.
        weights: Element weights (broadcastable), or ``None`` for unit weights.
        reduction: ``"none"``, ``"mean"``, ``"sum"`` or ``"batch_sum"``.
        axis: Axis or axes for ``"mean"`` and ``"sum"``.

    Returns:
        Mean Huber loss as a scalar value, or the reduced values.

    Raises:
        ValueError: If shapes do not match.
    """
    p, t = _prepare_arrays(predictions, targets)
    err = excluded_difference(p, t, mask=mask, weights=weights)
    return reduce_values(
        _huber_elementwise(err**2, jnp.abs(err), delta),
        mask=mask,
        weights=weights,
        reduction=reduction,
        axis=axis,
    )


def charbonnier_loss(  # noqa: DOC502  # raised by _prepare_arrays
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    epsilon: float = CHARBONNIER_EPSILON,
    alpha: float = CHARBONNIER_ALPHA,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
    axis: int | tuple[int, ...] | None = None,
) -> jax.Array:
    """Charbonnier loss, a differentiable L1: ``(e^2 + epsilon^2)^(alpha / 2)``.

    Note:
        Direction: LOWER (``epsilon^alpha`` = perfect).
        Range: [epsilon^alpha, inf).
        Not a true metric. Smooth at zero error, unlike MAE, so its gradient is
        finite everywhere; the usual choice for image restoration losses.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.
        epsilon: Smoothing constant; the loss at zero error.
        alpha: Exponent applied to the smoothed absolute error.
        mask: Elements to keep (boolean, broadcastable), or ``None`` for all.
        weights: Element weights (broadcastable), or ``None`` for unit weights.
        reduction: ``"none"``, ``"mean"``, ``"sum"`` or ``"batch_sum"``.
        axis: Axis or axes for ``"mean"`` and ``"sum"``.

    Returns:
        Mean Charbonnier loss as a scalar value, or the reduced values.

    Raises:
        ValueError: If shapes do not match.
    """
    p, t = _prepare_arrays(predictions, targets)
    diff = excluded_difference(p, t, mask=mask, weights=weights)
    smoothed = jnp.sqrt(diff**2 + epsilon**2) ** alpha
    return reduce_values(smoothed, mask=mask, weights=weights, reduction=reduction, axis=axis)


def quantile_loss(  # noqa: DOC502  # raised by _prepare_arrays
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    quantile: float = QUANTILE_LEVEL,
) -> jax.Array:
    """Quantile (pinball) loss for quantile regression.

    Asymmetric loss: ``L = q * max(0, t - p) + (1 - q) * max(0, p - t)``.
    At ``quantile=0.5``, equivalent to ``0.5 * MAE``.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        Not a true metric -- asymmetric by design.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.
        quantile: Target quantile in (0, 1). 0.5 = median.

    Returns:
        Mean quantile loss as a scalar value.

    Raises:
        ValueError: If shapes do not match.
    """
    p, t = _prepare_arrays(predictions, targets)
    return jnp.mean(_quantile_elementwise(p - t, quantile))


def log_cosh_loss(predictions: ArrayLike, targets: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Log-cosh loss.

    Computes ``mean(log(cosh(predictions - targets)))``. Smooth approximation
    to MAE: approximately quadratic for small errors, linear for large errors.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        Not a true metric.
        Twice differentiable everywhere (unlike MAE), making it suitable
        for second-order optimization methods.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.

    Returns:
        Mean log-cosh loss as a scalar value.

    Raises:
        ValueError: If shapes do not match.
    """
    p, t = _prepare_arrays(predictions, targets)
    err = p - t
    # Numerically stable: log(cosh(x)) = logaddexp(x, -x) - log(2)
    return jnp.mean(jnp.logaddexp(err, -err) - jnp.log(2.0))


def smape(predictions: ArrayLike, targets: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Symmetric mean absolute percentage error.

    Computes ``mean(|p - t| / ((|p| + |t|) / 2))``. Unlike MAPE, SMAPE is
    symmetric: ``SMAPE(p, t) = SMAPE(t, p)``.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, 2].
        Not a true metric -- normalization breaks metric space axioms.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.

    Returns:
        SMAPE as a scalar value.

    Raises:
        ValueError: If shapes do not match.
    """
    p, t = _prepare_arrays(predictions, targets)
    numerator = jnp.abs(p - t)
    denominator = (jnp.abs(p) + jnp.abs(t)) / 2.0
    return jnp.mean(safe_divide(numerator, denominator))


def crps(  # noqa: DOC502  # raised by _prepare_ensemble_arrays, sanitize_sample_inputs, reduce_values
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> jax.Array:
    """Continuous ranked probability score for ensemble forecasts.

    Computes the empirical ensemble CRPS:
    ``mean(|X - y|) - 0.5 * mean(|X_i - X_j|)`` averaged over samples.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        Proper scoring rule for probabilistic forecasts.

    Args:
        predictions: Forecast ensemble with shape ``(n_samples, n_members)``.
        targets: Observed targets with shape ``(n_samples,)``. A scalar target
            is accepted for a single forecast sample.
        mask: Samples to keep (boolean, shape ``(n_samples,)`` or scalar), or
            ``None`` for all samples.
        weights: Per-sample weights (shape ``(n_samples,)`` or scalar), or
            ``None`` for unit weights.
        reduction: One of ``"none"``, ``"mean"``, ``"sum"``, ``"batch_sum"``.

    Returns:
        Reduced empirical CRPS as a scalar JAX array, or per-sample values when
        ``reduction="none"``.

    Raises:
        ValueError: If inputs do not have compatible ensemble forecast shapes,
            ``mask`` / ``weights`` are not per sample, or ``reduction`` is invalid.
    """
    pred, target = _prepare_ensemble_arrays(predictions, targets)
    keep_mask = sample_keep_mask(pred, target, mask=mask, weights=weights)
    return reduce_values(
        per_sample_crps(pred, target, fair=False, keep_mask=keep_mask),
        mask=mask,
        weights=weights,
        reduction=reduction,
    )


def per_sample_relative_l2(predictions: ArrayLike, targets: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Relative L2 error of each sample, ``||pred_i - target_i|| / ||target_i||``.

    Each leading-axis sample is flattened before the norms are taken (the PDEBench
    convention for operator learning). Halves both inputs before differencing
    (avoiding overflow near ``finfo.max``) and evaluates the ratio via
    :func:`substrax.math.scaled_norm_ratio`, returning ``NaN`` with finite zero
    gradient for any zero-norm target.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        Returns one value per sample, so it is not a registered metric; see
        ``relative_l2_error`` for the mean.

    Args:
        predictions: Predicted fields with shape ``(n_samples, *field_dims)``.
        targets: Ground truth fields, same shape.

    Returns:
        Per-sample relative L2 errors with shape ``(n_samples,)``.

    Raises:
        ValueError: If shapes do not match.
    """
    p, t = _promote_working_float(*_prepare_arrays(predictions, targets))
    return _relative_l2_of_arrays(p, t)


@jax.jit(inline=True)
def _relative_l2_of_arrays(pred: jax.Array, target: jax.Array) -> jax.Array:
    """:func:`per_sample_relative_l2` of floating-point arrays already converted and checked.

    For :func:`relative_l2_error`, which converts its inputs once to substitute the excluded
    samples; converting them again costs eager dispatch for nothing. Halves both inputs
    before differencing and evaluates the norm ratio via
    :func:`substrax.math.scaled_norm_ratio`.

    Args:
        pred: Predicted fields, ``(n_samples, *field_dims)`` in working floating dtype.
        target: Ground truth fields, the same shape and dtype.

    Returns:
        Per-sample relative L2 errors, ``(n_samples,)``.
    """
    batch = pred.shape[0]
    return relative_l2_norm_ratio(pred.reshape(batch, -1), target.reshape(batch, -1), axis=1)


def relative_l2_error(  # noqa: DOC502  # raised by _prepare_arrays, sample_keep_mask, reduce_values
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
    axis: int | tuple[int, ...] | None = None,
) -> jax.Array:
    """Mean over samples of the per-sample relative L2 error.

    Differs from ``relative_error``, which takes one global norm ratio over the
    whole array: this is the batch mean of ``||pred_i - target_i|| / ||target_i||``.
    Active samples with a zero-norm target return ``NaN`` (which propagates through
    the reduction); masked-out samples and zero-weighted ``NaN`` samples are excluded
    with zero value and zero gradient.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).

    Args:
        predictions: Predicted fields with shape ``(n_samples, *field_dims)``.
        targets: Ground truth fields, same shape.
        mask: Samples to keep (boolean, shape ``(n_samples,)``), or ``None`` for all.
        weights: Per-sample weights, or ``None`` for unit weights.
        reduction: ``"none"``, ``"mean"``, ``"sum"`` or ``"batch_sum"``.
        axis: Axis for ``"mean"`` and ``"sum"``.

    Returns:
        Scalar mean relative L2 error as a JAX array, or the reduced values.

    Raises:
        ValueError: If shapes do not match, or if ``mask`` or ``weights`` is dimensioned
            against the field rather than the sample axis.
    """
    if mask is None and weights is None:
        return reduce_values(
            per_sample_relative_l2(predictions, targets), reduction=reduction, axis=axis
        )
    p, t = _promote_working_float(*_prepare_arrays(predictions, targets))
    keep_samples = sample_keep_mask(p, t, mask=mask, weights=weights)
    if keep_samples is not None:
        sample_ndim = len(keep_samples.shape)
        field_keep = keep_samples.reshape(keep_samples.shape + (1,) * (p.ndim - sample_ndim))
        p = substitute_excluded(p, field_keep)
        t = substitute_excluded(t, field_keep)
    per_sample = _relative_l2_of_arrays(p, t)
    if keep_samples is not None:
        if weights is None:
            per_sample = jnp.where(keep_samples, per_sample, jnp.zeros_like(per_sample))
        else:
            w_arr = jnp.broadcast_to(jnp.asarray(weights), per_sample.shape)
            per_sample = substitute_excluded(per_sample, keep_samples, w_arr)
    return reduce_values(
        per_sample,
        mask=mask,
        weights=weights,
        reduction=reduction,
        axis=axis,
    )


def _validate_h1_inputs(
    predictions: ArrayLike,
    targets: ArrayLike,
    prediction_gradients: ArrayLike,
    target_gradients: ArrayLike,
    quadrature_weights: ArrayLike | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None, int, int]:
    """Validate and promote H1 field/gradient arrays and optional quadrature weights."""
    p, t = _prepare_arrays(predictions, targets)
    gp, gt = jnp.asarray(prediction_gradients), jnp.asarray(target_gradients)
    if gp.shape != gt.shape:
        msg = (
            f"the gradient arrays must have one shape: prediction_gradients {gp.shape} vs "
            f"target_gradients {gt.shape}"
        )
        raise ValueError(msg)
    if gp.ndim != p.ndim + 1 or gp.shape[:-1] != p.shape:
        msg = (
            f"the gradient arrays must be the field's shape {p.shape} plus one trailing axis "
            f"of components, got {gp.shape}"
        )
        raise ValueError(msg)
    p, t, gp, gt = _promote_working_float(p, t, gp, gt)
    batch, points = p.shape[0], int(math.prod(p.shape[1:]))
    if quadrature_weights is None:
        w: jax.Array | None = None
    else:
        given = jnp.asarray(quadrature_weights, dtype=p.dtype)
        if given.shape not in {p.shape[1:], p.shape}:
            msg = (
                f"quadrature_weights must have the points' shape {p.shape[1:]} or the field's "
                f"{p.shape}, got {given.shape}"
            )
            raise ValueError(msg)
        w = given.reshape(-1, points)
    return p, t, gp, gt, w, batch, points


def _h1_squares(  # noqa: DOC502  # raised by _validate_h1_inputs
    predictions: ArrayLike,
    targets: ArrayLike,
    prediction_gradients: ArrayLike,
    target_gradients: ArrayLike,
    quadrature_weights: ArrayLike | None,
) -> tuple[jax.Array, jax.Array]:
    """Per sample, the weighted sums of squares of the H1 error and of the target.

    ``sum_q w_q (e_q^2 + |grad e_q|^2)`` and the same of the target, with ``w = 1 / Q`` (a
    domain of measure 1) when no weights are given.

    Args:
        predictions: Predicted field, ``(n_samples, *points)``.
        targets: Target field, the same shape.
        prediction_gradients: Gradient of the predicted field, ``(n_samples, *points, dims)``.
        target_gradients: Gradient of the target field, the same shape.
        quadrature_weights: Weight of each point, the shape of ``points`` or of the field, or
            ``None`` for ``1 / Q``.

    Returns:
        The error's and the target's sums of squares, each ``(n_samples,)``.

    Raises:
        ValueError: If shapes do not match, the gradients are not the field's shape plus one
            axis, or the weights fit neither the points nor the field.
    """
    p, t, gp, gt, w_opt, batch, points = _validate_h1_inputs(
        predictions, targets, prediction_gradients, target_gradients, quadrature_weights
    )
    w = jnp.full((1, points), 1.0 / points, dtype=p.dtype) if w_opt is None else w_opt
    error = jnp.square(p - t).reshape(batch, points) + jnp.sum(
        jnp.square(gp - gt), axis=-1
    ).reshape(batch, points)
    target = jnp.square(t).reshape(batch, points) + jnp.sum(jnp.square(gt), axis=-1).reshape(
        batch, points
    )
    return jnp.sum(w * error, axis=1), jnp.sum(w * target, axis=1)


def per_sample_h1_error(  # noqa: DOC502  # raised by _h1_squares
    predictions: ArrayLike,
    targets: ArrayLike,
    prediction_gradients: ArrayLike,
    target_gradients: ArrayLike,
    *,
    quadrature_weights: ArrayLike | None = None,
) -> jax.Array:
    """The H1 (Sobolev) norm of each sample's error, from the field and its gradient.

    ``||e||_H1 = sqrt(sum_q w_q (e_q^2 + |grad e_q|^2))``: Firedrake's ``errornorm(..., "H1")``,
    ``int (e, e) + (grad e, grad e) dx`` (``firedrake/norms.py``), evaluated by quadrature
    over each sample's points. The default weights ``1 / Q`` give the mean over the points
    of a domain of measure 1; pass quadrature weights that sum to the domain's measure for
    the integral itself. The derivative at a perfect match is 0, not NaN.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        Returns one value per sample; see ``h1_error`` for the mean.

    Args:
        predictions: Predicted field, ``(n_samples, *points)``.
        targets: Target field, the same shape.
        prediction_gradients: Gradient of the predicted field, ``(n_samples, *points, dims)``.
        target_gradients: Gradient of the target field, the same shape.
        quadrature_weights: Weight of each point, the shape of ``points`` or of the field, or
            ``None`` for the uniform ``1 / Q``.

    Returns:
        Per-sample H1 errors, ``(n_samples,)``.

    Raises:
        ValueError: If shapes do not match, the gradients are not the field's shape plus one
            axis, or the weights fit neither the points nor the field.
    """
    error, _ = _h1_squares(
        predictions, targets, prediction_gradients, target_gradients, quadrature_weights
    )
    return safe_root(error)


def per_sample_relative_h1(  # noqa: DOC502  # raised by _h1_squares
    predictions: ArrayLike,
    targets: ArrayLike,
    prediction_gradients: ArrayLike,
    target_gradients: ArrayLike,
    *,
    quadrature_weights: ArrayLike | None = None,
) -> jax.Array:
    """Each sample's H1 error divided by the H1 norm of its target, with the same weights.

    The ratio does not depend on the domain's measure, so uniform weights give the same value
    as any constant rescaling of them. Uniform weights delegate to
    :func:`~calibrax.metrics._utils.relative_l2_norm_ratio`; explicit quadrature weights
    (including signed rules with negative weights) stay inside the power-of-two-rescaled
    quadratic sums. Returns ``NaN`` with finite zero gradient whenever the target's weighted H1
    sum is not positive or the error's weighted H1 sum is negative.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        Returns one value per sample; see ``relative_h1_error`` for the mean.

    Args:
        predictions: Predicted field, ``(n_samples, *points)``.
        targets: Target field, the same shape.
        prediction_gradients: Gradient of the predicted field, ``(n_samples, *points, dims)``.
        target_gradients: Gradient of the target field, the same shape.
        quadrature_weights: Weight of each point, the shape of ``points`` or of the field, or
            ``None`` for the uniform ``1 / Q``.

    Returns:
        Per-sample relative H1 errors, ``(n_samples,)``.

    Raises:
        ValueError: If shapes do not match, the gradients are not the field's shape plus one
            axis, or the weights fit neither the points nor the field.
    """
    p, t, gp, gt, w_opt, batch, points = _validate_h1_inputs(
        predictions, targets, prediction_gradients, target_gradients, quadrature_weights
    )
    p_cat = jnp.concatenate([p.reshape(batch, points, 1), gp.reshape(batch, points, -1)], axis=-1)
    t_cat = jnp.concatenate([t.reshape(batch, points, 1), gt.reshape(batch, points, -1)], axis=-1)
    if w_opt is None:
        return relative_l2_norm_ratio(p_cat.reshape(batch, -1), t_cat.reshape(batch, -1), axis=1)
    dtype = p_cat.dtype
    half = dtype.type(0.5)
    zero = dtype.type(0.0)
    one = dtype.type(1.0)
    two = dtype.type(2.0)
    e_half = half * p_cat - half * t_cat
    d_e = pow2_divisor(jnp.max(jnp.abs(e_half), axis=(1, 2)))
    d_t = pow2_divisor(jnp.max(jnp.abs(t_cat), axis=(1, 2)))
    d_w = pow2_divisor(jnp.max(jnp.abs(w_opt), axis=1))
    e_unit = e_half / d_e[:, None, None]
    t_unit = t_cat / d_t[:, None, None]
    w_unit = w_opt / d_w[:, None]
    se = jnp.sum(w_unit * jnp.sum(jnp.square(e_unit), axis=-1), axis=1)
    st = jnp.sum(w_unit * jnp.sum(jnp.square(t_unit), axis=-1), axis=1)
    valid = (st > zero) & (se >= zero)
    safe_se = jnp.where(valid, se, zero)
    safe_st = jnp.where(valid, st, one)
    safe_de = jnp.where(valid & (se > zero), d_e, d_t)
    ratio = two * (safe_root(safe_se) / safe_root(safe_st)) * (safe_de / d_t)
    return nan_when_false(valid, ratio)


def h1_error(  # noqa: DOC502  # raised by _h1_squares
    predictions: ArrayLike,
    targets: ArrayLike,
    prediction_gradients: ArrayLike,
    target_gradients: ArrayLike,
    *,
    quadrature_weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> jax.Array:
    """Mean over samples of the per-sample H1 error (``per_sample_h1_error``).

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).

    Args:
        predictions: Predicted field, ``(n_samples, *points)``.
        targets: Target field, the same shape.
        prediction_gradients: Gradient of the predicted field, ``(n_samples, *points, dims)``.
        target_gradients: Gradient of the target field, the same shape.
        quadrature_weights: Weight of each point, the shape of ``points`` or of the field, or
            ``None`` for the uniform ``1 / Q``.
        reduction: ``"none"``, ``"mean"``, ``"sum"`` or ``"batch_sum"``.

    Returns:
        Scalar mean H1 error, or the reduced values.

    Raises:
        ValueError: If shapes do not match, the gradients are not the field's shape plus one
            axis, or the weights fit neither the points nor the field.
    """
    return reduce_values(
        per_sample_h1_error(
            predictions,
            targets,
            prediction_gradients,
            target_gradients,
            quadrature_weights=quadrature_weights,
        ),
        reduction=reduction,
    )


def relative_h1_error(  # noqa: DOC502  # raised by _h1_squares
    predictions: ArrayLike,
    targets: ArrayLike,
    prediction_gradients: ArrayLike,
    target_gradients: ArrayLike,
    *,
    quadrature_weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> jax.Array:
    """Mean over samples of the per-sample relative H1 error (``per_sample_relative_h1``).

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).

    Args:
        predictions: Predicted field, ``(n_samples, *points)``.
        targets: Target field, the same shape.
        prediction_gradients: Gradient of the predicted field, ``(n_samples, *points, dims)``.
        target_gradients: Gradient of the target field, the same shape.
        quadrature_weights: Weight of each point, the shape of ``points`` or of the field, or
            ``None`` for the uniform ``1 / Q``.
        reduction: ``"none"``, ``"mean"``, ``"sum"`` or ``"batch_sum"``.

    Returns:
        Scalar mean relative H1 error, or the reduced values.

    Raises:
        ValueError: If shapes do not match, the gradients are not the field's shape plus one
            axis, or the weights fit neither the points nor the field.
    """
    return reduce_values(
        per_sample_relative_h1(
            predictions,
            targets,
            prediction_gradients,
            target_gradients,
            quadrature_weights=quadrature_weights,
        ),
        reduction=reduction,
    )


def _broadcast_bool_mask(mask: ArrayLike | None, shape: tuple[int, ...]) -> jax.Array:
    """Broadcast an optional boolean mask to ``shape`` (all-``True`` when ``None``)."""
    if mask is None:
        return jnp.ones(shape, dtype=bool)
    return jnp.broadcast_to(as_bool_mask(mask), shape)


def _masked_rae(p: jax.Array, t: jax.Array, keep: jax.Array) -> jax.Array:
    """Compute masked RAE on already-validated working-float arrays of identical shape."""
    dtype = p.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    safe_p = jnp.where(keep, p, zero)
    safe_t = jnp.where(keep, t, zero)
    count = jnp.sum(keep.astype(dtype))
    has_data = count > zero
    safe_count = jnp.where(has_data, count, one)

    mean_t = jnp.sum(safe_t) / safe_count
    dt1 = jnp.where(keep, safe_t - mean_t, zero)
    dt = jnp.where(keep, dt1 - jnp.sum(dt1) / safe_count, zero)
    numer = jnp.sum(jnp.where(keep, jnp.abs(safe_p - safe_t), zero))
    denom = jnp.sum(jnp.abs(dt))
    all_finite = jnp.all(jnp.where(keep, jnp.isfinite(p) & jnp.isfinite(t), True))
    valid = has_data & all_finite & (denom > zero)
    safe_denom = jnp.where(valid, denom, one)
    return nan_when_false(valid, numer / safe_denom)


def relative_absolute_error(  # noqa: DOC502  # raised by _prepare_arrays
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
) -> jax.Array:
    """Relative absolute error (RAE): ``sum(|p - t|) / sum(|t - mean(t)|)``.

    Values below ``1.0`` beat a constant mean predictor. Returns ``NaN`` when
    the targets have zero dispersion, the mask is empty, or any unmasked input
    is non-finite.

    Note:
        Direction: LOWER (0.0 = perfect, 1.0 = mean predictor).
        Range: [0, inf).

    Args:
        predictions: Predicted values, any shape.
        targets: Target values, matching ``predictions``'s shape.
        mask: Optional boolean mask broadcastable to ``targets`` marking entries
            to include. Masked-out ``NaN`` values do not poison the result.

    Returns:
        Scalar RAE as a JAX array, or ``NaN`` when undefined.

    Raises:
        ValueError: If ``predictions`` and ``targets`` differ in shape.
    """
    p, t = _promote_working_float(*_prepare_arrays(predictions, targets))
    keep = _broadcast_bool_mask(mask, t.shape)
    return _masked_rae(p, t, keep)


def macro_relative_absolute_error(  # noqa: DOC502  # raised by _prepare_arrays
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
) -> jax.Array:
    """Macro-averaged RAE (MA-RAE) across columns of a 2D multi-task panel.

    Computes :func:`relative_absolute_error` independently for each task column
    (axis ``1``) and averages across tasks with finite RAE. Tasks with zero
    unmasked variance or zero unmasked observations are skipped; returns ``NaN``
    when no task has a finite RAE.

    Note:
        Direction: LOWER (0.0 = perfect, 1.0 = per-task mean predictor).
        Range: [0, inf).

    Args:
        predictions: 2D predicted matrix of shape ``(n_samples, n_tasks)``.
        targets: 2D target matrix of shape ``(n_samples, n_tasks)``.
        mask: Optional boolean mask broadcastable to ``(n_samples, n_tasks)``.

    Returns:
        Scalar MA-RAE as a JAX array, or ``NaN`` when no task is defined.

    Raises:
        ValueError: If inputs are not 2D or differ in shape.
    """
    p, t = _promote_working_float(*_prepare_arrays(predictions, targets))
    if p.ndim != 2:  # noqa: PLR2004
        msg = (
            f"macro_relative_absolute_error requires 2D (n_samples, n_tasks) inputs; got {p.shape}."
        )
        raise ValueError(msg)
    keep = _broadcast_bool_mask(mask, t.shape)
    per_task = jax.vmap(_masked_rae, in_axes=(1, 1, 1))(p, t, keep)
    valid_tasks = jnp.isfinite(per_task)
    n_valid = jnp.sum(valid_tasks.astype(p.dtype))
    zero = jnp.asarray(0.0, dtype=p.dtype)
    one = jnp.asarray(1.0, dtype=p.dtype)
    has_valid = n_valid > zero
    safe_vals = jnp.where(valid_tasks, per_task, zero)
    safe_n = jnp.where(has_valid, n_valid, one)
    return nan_when_false(has_valid, jnp.sum(safe_vals) / safe_n)


def _masked_positive_log_ratios(
    predictions: ArrayLike,
    targets: ArrayLike,
    mask: ArrayLike | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return ``(log_ratios, keep, count, all_valid)`` with gradient-safe positive guards."""
    p, t = _promote_working_float(*_prepare_arrays(predictions, targets))
    keep = _broadcast_bool_mask(mask, t.shape)
    dtype = p.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    pos_and_finite = jnp.isfinite(p) & jnp.isfinite(t) & (p > 0.0) & (t > 0.0)
    all_valid = jnp.all(jnp.where(keep, pos_and_finite, True))
    safe_lane = keep & pos_and_finite
    safe_p = jnp.where(safe_lane, p, one)
    safe_t = jnp.where(safe_lane, t, one)
    log_ratios = jnp.where(
        safe_lane, jnp.log(safe_p) - jnp.log(safe_t), jnp.asarray(0.0, dtype=dtype)
    )
    count = jnp.sum(keep.astype(dtype))
    return log_ratios, keep, count, all_valid & (count > 0.0)


def average_fold_error(  # noqa: DOC502  # raised by _prepare_arrays
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
) -> jax.Array:
    """Average fold error (AFE): ``exp(mean(log(predictions / targets)))``.

    Signed multiplicative bias ratio for strictly positive quantities
    (``1.0`` = unbiased, ``> 1.0`` = over-prediction, ``< 1.0`` = under-prediction).
    Mathematically identical to ``10 ** mean(log10(predictions / targets))``.
    Returns ``NaN`` when any unmasked entry is non-positive or non-finite, or
    when the mask is empty.

    Note:
        Direction: INFO (1.0 = unbiased).
        Range: (0, inf).

    Args:
        predictions: Strictly positive predicted values, any shape.
        targets: Strictly positive observed values, matching ``predictions``'s shape.
        mask: Optional boolean mask broadcastable to ``targets``.

    Returns:
        Scalar AFE as a JAX array, or ``NaN`` when undefined.

    Raises:
        ValueError: If ``predictions`` and ``targets`` differ in shape.
    """
    log_ratios, _keep, count, valid = _masked_positive_log_ratios(predictions, targets, mask)
    dtype = log_ratios.dtype
    safe_count = jnp.where(valid, count, jnp.asarray(1.0, dtype=dtype))
    mean_log_ratio = jnp.where(
        valid, jnp.sum(log_ratios) / safe_count, jnp.asarray(0.0, dtype=dtype)
    )
    return nan_when_false(valid, jnp.exp(mean_log_ratio))


def geometric_mean_fold_error(  # noqa: DOC502  # raised by _prepare_arrays
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
) -> jax.Array:
    """Geometric mean fold error (GMFE / AAFE): ``exp(mean(|log(predictions / targets)|))``.

    Unsigned multiplicative accuracy ratio for strictly positive quantities
    (``1.0`` = exact agreement; symmetric in ``predictions`` and ``targets``).
    Mathematically identical to absolute average fold error (AAFE),
    ``10 ** mean(|log10(predictions / targets)|)``. Returns ``NaN`` when any
    unmasked entry is non-positive or non-finite, or when the mask is empty.

    Note:
        Direction: LOWER (1.0 = perfect).
        Range: [1, inf).

    Args:
        predictions: Strictly positive predicted values, any shape.
        targets: Strictly positive observed values, matching ``predictions``'s shape.
        mask: Optional boolean mask broadcastable to ``targets``.

    Returns:
        Scalar GMFE / AAFE as a JAX array, or ``NaN`` when undefined.

    Raises:
        ValueError: If ``predictions`` and ``targets`` differ in shape.
    """
    log_ratios, _keep, count, valid = _masked_positive_log_ratios(predictions, targets, mask)
    dtype = log_ratios.dtype
    safe_count = jnp.where(valid, count, jnp.asarray(1.0, dtype=dtype))
    mean_abs_log = jnp.where(
        valid, jnp.sum(jnp.abs(log_ratios)) / safe_count, jnp.asarray(0.0, dtype=dtype)
    )
    return nan_when_false(valid, jnp.exp(mean_abs_log))


def within_fold_fraction(  # noqa: DOC502  # raised by _prepare_arrays
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    fold: float = 2.0,
    mask: ArrayLike | None = None,
) -> jax.Array:
    """Fraction of positive pairs within a multiplicative ``fold`` factor.

    Evaluates ``mean(|log(predictions / targets)| <= log(fold))`` over unmasked
    entries, avoiding ratio overflow/underflow. Returns ``NaN`` when any
    unmasked entry is non-positive or non-finite, or when the mask is empty.

    Note:
        Direction: HIGHER (1.0 = all predictions within ``fold``).
        Range: [0, 1].

    Args:
        predictions: Strictly positive predicted values, any shape.
        targets: Strictly positive observed values, matching ``predictions``'s shape.
        fold: Multiplicative tolerance factor ``>= 1.0`` (default ``2.0``).
        mask: Optional boolean mask broadcastable to ``targets``.

    Returns:
        Scalar fraction in ``[0, 1]`` as a JAX array, or ``NaN`` when undefined.

    Raises:
        ValueError: If ``fold`` is not finite or ``< 1.0``, or if input shapes differ.
    """
    if not math.isfinite(fold) or fold < 1.0:
        msg = f"fold must be finite and >= 1.0; got {fold!r}"
        raise ValueError(msg)
    log_ratios, keep, count, valid = _masked_positive_log_ratios(predictions, targets, mask)
    dtype = log_ratios.dtype
    log_fold = jnp.asarray(math.log(fold), dtype=dtype)
    within = keep & (jnp.abs(log_ratios) <= log_fold)
    safe_count = jnp.where(valid, count, jnp.asarray(1.0, dtype=dtype))
    return nan_when_false(valid, jnp.sum(within.astype(dtype)) / safe_count)
