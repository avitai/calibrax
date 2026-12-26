"""Calibration metrics for probability calibration assessment.

Pure functions for measuring how well predicted probabilities match
observed frequencies. Calibration metrics differ from classification
metrics: classification asks "which class?" while calibration asks
"how reliable is the stated confidence?"

Includes 10 functions: brier_score, expected_calibration_error,
maximum_calibration_error, reliability_diagram_bins,
brier_decomposition, adaptive_calibration_error, classwise_ece,
exceedance_calibration, false_discovery_proportion, empirical_power.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from substrax.math import as_bool_mask, working_float_dtype
from substrax.solver import nan_when_false
from substrax.validation import validate_positive_int

from calibrax.metrics._utils import (
    _EPSILON,
    _prepare_arrays,
    _promote_working_float,
    excluded_difference,
    reduce_values,
    safe_divide,
)


def _bin_predictions(
    predictions: ArrayLike,
    targets: ArrayLike,
    num_bins: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Bin predictions into equal-width confidence bins.

    Args:
        predictions: Predicted probabilities in [0, 1].
        targets: Binary ground truth (0 or 1).
        num_bins: Number of equal-width bins.

    Returns:
        Tuple of (bin_accuracies, bin_confidences, bin_counts, bin_edges)
        as JAX arrays.
    """
    p, t = _prepare_arrays(predictions, targets)
    out_dtype = working_float_dtype(p.dtype, t.dtype)
    p, t = p.ravel().astype(out_dtype), t.ravel().astype(out_dtype)
    bin_edges = jnp.linspace(0.0, 1.0, num_bins + 1, dtype=out_dtype)

    # Assign each prediction to a bin (0-indexed)
    bin_indices = jnp.digitize(p, bin_edges[1:-1])
    bin_indices = jnp.clip(bin_indices, 0, num_bins - 1)

    # One-hot encode bin membership: shape (n, num_bins)
    one_hot = jnp.eye(num_bins, dtype=out_dtype)[bin_indices]

    bin_counts = jnp.sum(one_hot, axis=0)
    zero = jnp.asarray(0.0, dtype=out_dtype)
    eps = jnp.asarray(_EPSILON, dtype=out_dtype)
    bin_accuracies = jnp.where(
        bin_counts > zero,
        jnp.sum(one_hot * t[:, None], axis=0) / (bin_counts + eps),
        zero,
    )
    bin_confidences = jnp.where(
        bin_counts > zero,
        jnp.sum(one_hot * p[:, None], axis=0) / (bin_counts + eps),
        zero,
    )

    return bin_accuracies, bin_confidences, bin_counts, bin_edges


def brier_score(  # noqa: DOC502  # raised by _prepare_arrays, reduce_values
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
    axis: int | tuple[int, ...] | None = None,
) -> jax.Array:
    """Brier score: mean squared error between probabilities and outcomes.

    Note:
        Direction: LOWER (0.0 = perfect calibration).
        Range: [0, 1].
        Strictly proper scoring rule — minimized by the true predictive
        distribution.

    Args:
        predictions: Predicted probabilities in ``[0, 1]``.
        targets: Binary ground truth (``0`` or ``1``), matching ``predictions``'s shape.
        mask: Elements to keep (boolean, broadcastable), or ``None`` for all.
        weights: Element weights (broadcastable), or ``None`` for unit weights.
        reduction: ``"none"``, ``"mean"``, ``"sum"`` or ``"batch_sum"``.
        axis: Axis or axes for ``"mean"`` and ``"sum"``.

    Returns:
        Brier score as a scalar value, or the reduced values.

    Raises:
        ValueError: If shapes do not match or ``reduction`` is invalid.
    """
    p, t = _promote_working_float(*_prepare_arrays(predictions, targets))
    diff = excluded_difference(p, t, mask=mask, weights=weights)
    return reduce_values(diff**2, mask=mask, weights=weights, reduction=reduction, axis=axis)


def expected_calibration_error(
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    num_bins: int = 10,
) -> jax.Array:
    """Expected calibration error (ECE).

    Weighted average of |accuracy - confidence| across equal-width bins.

    Note:
        Direction: LOWER (0.0 = perfectly calibrated).
        Range: [0, 1].
        NOT a proper scoring rule. Sensitive to bin count — prefer
        adaptive_calibration_error for robustness.

    Args:
        predictions: Predicted probabilities in [0, 1].
        targets: Binary ground truth (0 or 1).
        num_bins: Number of equal-width bins.

    Returns:
        ECE as a scalar value.
    """
    bin_acc, bin_conf, bin_counts, _ = _bin_predictions(predictions, targets, num_bins)
    n = jnp.sum(bin_counts)
    weights = safe_divide(bin_counts, n)
    return jnp.sum(weights * jnp.abs(bin_acc - bin_conf))


def maximum_calibration_error(
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    num_bins: int = 10,
) -> jax.Array:
    """Maximum calibration error (MCE).

    Maximum |accuracy - confidence| across all non-empty bins.

    Note:
        Direction: LOWER (0.0 = perfectly calibrated).
        Range: [0, 1].
        NOT a proper scoring rule. Reports worst-case bin calibration.

    Args:
        predictions: Predicted probabilities in [0, 1].
        targets: Binary ground truth (0 or 1).
        num_bins: Number of equal-width bins.

    Returns:
        MCE as a scalar value.
    """
    bin_acc, bin_conf, bin_counts, _ = _bin_predictions(predictions, targets, num_bins)
    errors = jnp.abs(bin_acc - bin_conf)
    # Only consider non-empty bins
    errors = jnp.where(bin_counts > 0, errors, 0.0)
    return jnp.max(errors)


def reliability_diagram_bins(
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    num_bins: int = 10,
) -> dict[str, jax.Array]:
    """Compute binned statistics for reliability diagram plotting.

    Note:
        Not a scalar metric — returns a dict for visualization.
        NOT registered in MetricRegistry.

    Args:
        predictions: Predicted probabilities in [0, 1].
        targets: Binary ground truth (0 or 1).
        num_bins: Number of equal-width bins.

    Returns:
        Dictionary with keys: bin_edges, bin_accuracies,
        bin_confidences, bin_counts.
    """
    bin_acc, bin_conf, bin_counts, bin_edges = _bin_predictions(predictions, targets, num_bins)
    return {
        "bin_edges": bin_edges,
        "bin_accuracies": bin_acc,
        "bin_confidences": bin_conf,
        "bin_counts": bin_counts,
    }


def brier_decomposition(
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    num_bins: int = 10,
) -> dict[str, jax.Array]:
    """Decompose Brier score into calibration, resolution, uncertainty.

    Property: ``brier_score = calibration - resolution + uncertainty``.

    Note:
        Not a scalar metric — returns a dict with decomposition components.
        NOT registered in MetricRegistry.

    Args:
        predictions: Predicted probabilities in [0, 1].
        targets: Binary ground truth (0 or 1).
        num_bins: Number of equal-width bins.

    Returns:
        Dictionary with keys: calibration, resolution, uncertainty, brier.
    """
    bin_acc, bin_conf, bin_counts, _ = _bin_predictions(predictions, targets, num_bins)
    t = jnp.asarray(targets).ravel()
    n = jnp.sum(bin_counts)
    base_rate = jnp.mean(t)

    # Calibration (reliability): how well probabilities match frequencies
    calibration = jnp.sum(bin_counts * (bin_acc - bin_conf) ** 2) / (n + _EPSILON)

    # Resolution (sharpness): how much forecasts differ from base rate
    resolution = jnp.sum(bin_counts * (bin_acc - base_rate) ** 2) / (n + _EPSILON)

    # Uncertainty: inherent unpredictability
    uncertainty = base_rate * (1.0 - base_rate)

    return {
        "calibration": calibration,
        "resolution": resolution,
        "uncertainty": uncertainty,
        "brier": brier_score(predictions, targets),
    }


def adaptive_calibration_error(
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    num_bins: int = 10,
) -> jax.Array:
    """Adaptive calibration error (ACE) with equal-mass binning (Nixon et al. 2019).

    Uses equal-mass bins (equal number of samples per bin) instead of
    ECE's equal-width bins. More robust to imbalanced confidence
    distributions. The sorted predictions fill the bins in order, the first ``n % num_bins``
    bins taking one extra; bin membership depends only on the sample count, so it is fixed at
    trace time and the metric runs under ``jax.jit`` and ``jax.grad``.

    Note:
        Direction: LOWER (0.0 = perfectly calibrated).
        Range: [0, 1].
        NOT a proper scoring rule, but more robust than ECE.

    Args:
        predictions: Predicted probabilities in [0, 1].
        targets: Binary ground truth (0 or 1).
        num_bins: Number of equal-mass bins.

    Returns:
        ACE as a scalar value.
    """
    p, t = _prepare_arrays(predictions, targets)
    p, t = p.ravel(), t.ravel().astype(p.dtype)
    order = jnp.argsort(p)
    n = p.shape[0]

    # Each sorted position's bin: the first n % num_bins bins hold one sample more.
    size, extra = divmod(n, num_bins)
    bins = np.repeat(np.arange(num_bins), [size + 1] * extra + [size] * (num_bins - extra))
    counts = jnp.asarray(np.bincount(bins, minlength=num_bins), p.dtype)
    confidence = jax.ops.segment_sum(p[order], bins, num_segments=num_bins)
    accuracy = jax.ops.segment_sum(t[order], bins, num_segments=num_bins)
    # A bin's |mean accuracy - mean confidence| times its size is |sum gap|.
    return jnp.sum(jnp.where(counts > 0, jnp.abs(accuracy - confidence), 0.0)) / n


def classwise_ece(
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    num_bins: int = 10,
    num_classes: int | None = None,
) -> jax.Array:
    """Classwise expected calibration error for multiclass problems.

    Computes one-vs-rest ECE for each class, then averages. More
    informative than single ECE for multiclass calibration.

    Note:
        Direction: LOWER (0.0 = perfectly calibrated).
        Range: [0, 1].
        NOT a proper scoring rule.

    Args:
        predictions: Predicted probability array of shape ``(..., n_classes)``
            with at least two dimensions.
        targets: Ground truth class indices of shape ``predictions.shape[:-1]``.
        num_bins: Number of bins for per-class ECE.
        num_classes: Number of classes. Inferred from ``predictions.shape[-1]`` if None.

    Returns:
        Mean classwise ECE as a scalar value.

    Raises:
        ValueError: If ``predictions`` has fewer than two dimensions, leading
            dimensions do not match ``targets``, or ``num_classes`` does not
            match ``predictions.shape[-1]``.
    """
    p = jnp.asarray(predictions)
    t = jnp.asarray(targets).astype(jnp.int32)

    if p.ndim < 2:  # noqa: PLR2004
        msg = "classwise_ece requires at least 2D predictions (..., n_classes)"
        raise ValueError(msg)
    if p.shape[:-1] != t.shape:
        msg = f"Shape mismatch: predictions leading shape {p.shape[:-1]} vs targets {t.shape}"
        raise ValueError(msg)

    if num_classes is None:
        num_classes = p.shape[-1]
    elif num_classes != p.shape[-1]:
        msg = f"num_classes ({num_classes}) must match predictions.shape[-1] ({p.shape[-1]})"
        raise ValueError(msg)

    out_dtype = working_float_dtype(p.dtype)
    p_flat = p.astype(out_dtype).reshape(-1, p.shape[-1])
    t_flat = t.reshape(-1)

    def _ece_for_class(class_idx: jax.Array) -> jax.Array:
        class_probs = p_flat[:, class_idx]
        class_targets = (t_flat == class_idx).astype(out_dtype)
        return expected_calibration_error(class_probs, class_targets, num_bins=num_bins)

    class_indices = jnp.arange(num_classes, dtype=t_flat.dtype)
    per_class_ece = jax.vmap(_ece_for_class)(class_indices)
    return jnp.mean(per_class_ece)


def exceedance_calibration(  # noqa: DOC502  # raised by _prepare_arrays
    exceedance_probs: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    *,
    threshold: float,
    num_bins: int = 10,
) -> jax.Array:
    """Expected calibration error of exceedance probabilities ``P(Y > threshold)`` under censoring.

    Evaluates equal-width binned ECE strictly over rows whose exceedance truth
    is determined by ``[lower, upper]``:

    * exact (``lower == upper``): truth is ``lower > threshold``;
    * known above (``lower > threshold`` or ``lower == threshold < upper``): truth is ``1``;
    * known below (``upper <= threshold``): truth is ``0``;
    * ambiguous censored rows straddling ``threshold`` are excluded.

    Returns ``NaN`` when zero rows are resolvable, any bound is inverted
    (``lower > upper``), or any resolvable entry contains ``NaN``.

    Note:
        Direction: LOWER (0.0 = perfectly calibrated).
        Range: ``[0, 1]``. ``NaN`` when undefined.

    Args:
        exceedance_probs: Predicted exceedance probabilities ``P(Y > threshold)`` in ``[0, 1]``.
        lower: Lower ground-truth interval bounds (``-inf`` for left-censored).
        upper: Upper ground-truth interval bounds (``+inf`` for right-censored).
        threshold: Decision threshold ``t`` for the exceedance event ``Y > t``.
        num_bins: Number of equal-width probability bins (default ``10``).

    Returns:
        Scalar exceedance ECE as a JAX array, or ``NaN`` when undefined.

    Raises:
        ValueError: If input shapes differ or ``num_bins < 1``.
    """
    valid_num_bins = validate_positive_int(num_bins, "num_bins")
    lo_raw, hi_raw = _prepare_arrays(lower, upper)
    p_raw, _ = _prepare_arrays(exceedance_probs, lo_raw)
    dtype = working_float_dtype(p_raw.dtype, lo_raw.dtype, hi_raw.dtype)
    p = p_raw.ravel().astype(dtype)
    lo = lo_raw.ravel().astype(dtype)
    hi = hi_raw.ravel().astype(dtype)
    t = jnp.asarray(threshold, dtype=dtype)

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    known_above = (lo > t) | ((lo == t) & (hi > t))
    known_below = hi <= t
    resolvable = known_above | known_below
    has_nan = jnp.any(jnp.isnan(lo) | jnp.isnan(hi)) | jnp.any(resolvable & jnp.isnan(p))
    inverted = jnp.any(lo > hi)
    n_res = jnp.sum(resolvable.astype(dtype))
    valid = (~has_nan) & (~inverted) & (n_res > zero)

    safe_p = jnp.where(resolvable & (~jnp.isnan(p)), p, zero)
    truth = known_above.astype(dtype)
    res_f = resolvable.astype(dtype)

    bin_edges = jnp.linspace(0.0, 1.0, valid_num_bins + 1, dtype=dtype)
    bin_indices = jnp.clip(jnp.digitize(safe_p, bin_edges[1:-1]), 0, valid_num_bins - 1)
    one_hot = jnp.eye(valid_num_bins, dtype=dtype)[bin_indices] * res_f[:, None]

    bin_counts = jnp.sum(one_hot, axis=0)
    safe_bin_counts = jnp.where(bin_counts > zero, bin_counts, one)
    bin_acc = jnp.where(
        bin_counts > zero, jnp.sum(one_hot * truth[:, None], axis=0) / safe_bin_counts, zero
    )
    bin_conf = jnp.where(
        bin_counts > zero, jnp.sum(one_hot * safe_p[:, None], axis=0) / safe_bin_counts, zero
    )
    safe_n = jnp.where(valid, n_res, one)
    ece = jnp.sum((bin_counts / safe_n) * jnp.abs(bin_acc - bin_conf))
    return nan_when_false(valid, ece)


def false_discovery_proportion(selected: ArrayLike, is_null: ArrayLike) -> jax.Array:
    """Realized false discovery proportion ``V / max(R, 1)`` (Benjamini and Hochberg 1995).

    Evaluates the fraction of selected discoveries that belong to the null hypothesis.
    Making zero selections (``R == 0``) on a non-empty test set incurs zero false
    discoveries and returns ``0.0``; an empty test set returns ``NaN``.

    Note:
        Direction: LOWER (0.0 = zero false discoveries).
        Range: [0, 1]. ``NaN`` when ``selected`` is empty.

    Args:
        selected: Boolean or binary selection indicator (nonzero = selected).
        is_null: Boolean or binary null-hypothesis indicator (nonzero = true null).

    Returns:
        False discovery proportion as a scalar JAX array, or ``NaN`` on empty inputs.

    Raises:
        ValueError: If ``selected`` and ``is_null`` differ in size.
    """
    sel_raw = jnp.asarray(selected).ravel()
    null_raw = jnp.asarray(is_null).ravel()
    if sel_raw.size != null_raw.size:
        raise ValueError(
            f"Shape mismatch: selected has {sel_raw.size} elements, is_null has {null_raw.size}"
        )
    out_dtype = working_float_dtype(
        *(x.dtype for x in (sel_raw, null_raw) if jnp.issubdtype(x.dtype, jnp.floating))
    )
    if sel_raw.size == 0:
        return jnp.array(jnp.nan, dtype=out_dtype)

    sel = as_bool_mask(sel_raw)
    null = as_bool_mask(null_raw)
    n_sel = jnp.sum(sel.astype(out_dtype))
    n_false = jnp.sum((sel & null).astype(out_dtype))
    one = jnp.asarray(1.0, dtype=out_dtype)
    zero = jnp.asarray(0.0, dtype=out_dtype)
    return jnp.where(n_sel > zero, n_false / jnp.maximum(n_sel, one), zero)


def empirical_power(selected: ArrayLike, is_alternative: ArrayLike) -> jax.Array:
    """Realized discovery power (true positive selection rate among true alternatives).

    Note:
        Direction: HIGHER (1.0 = all true alternatives selected).
        Range: [0, 1]. ``NaN`` when ``selected`` is empty or zero true alternatives exist.

    Args:
        selected: Boolean or binary selection indicator (nonzero = selected).
        is_alternative: Boolean or binary alternative indicator (nonzero = true non-null).

    Returns:
        Empirical power as a scalar JAX array, or ``NaN`` when undefined.

    Raises:
        ValueError: If ``selected`` and ``is_alternative`` differ in size.
    """
    sel_raw = jnp.asarray(selected).ravel()
    alt_raw = jnp.asarray(is_alternative).ravel()
    if sel_raw.size != alt_raw.size:
        raise ValueError(
            f"Shape mismatch: selected has {sel_raw.size} elements, "
            f"is_alternative has {alt_raw.size}"
        )
    out_dtype = working_float_dtype(
        *(x.dtype for x in (sel_raw, alt_raw) if jnp.issubdtype(x.dtype, jnp.floating))
    )
    if sel_raw.size == 0:
        return jnp.array(jnp.nan, dtype=out_dtype)

    sel = as_bool_mask(sel_raw)
    alt = as_bool_mask(alt_raw)
    n_alt = jnp.sum(alt.astype(out_dtype))
    n_true_disc = jnp.sum((sel & alt).astype(out_dtype))
    zero = jnp.zeros((), dtype=out_dtype)
    has_alt = n_alt > zero
    safe_alt = jnp.where(has_alt, n_alt, jnp.asarray(1.0, dtype=out_dtype))
    return nan_when_false(has_alt, n_true_disc / safe_alt)
