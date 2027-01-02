"""Shared utilities for metric functions.

Provides numerical stability guards and validation helpers used across
all metric modules. Private module — not part of the public API.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike, DTypeLike
from substrax.math import (
    as_bool_mask,
    floor_at,
    pow2_divisor,
    safe_asinh,
    safe_divide,
    safe_hypot,
    safe_log as _substrax_safe_log,
    safe_norm,
    safe_root,
    scaled_norm,
    scaled_norm_ratio,
    working_float_dtype,
)
from substrax.solver import nan_when_false


_EPSILON = 1e-8
_EPSILON_CLIP = 1e-7
#: The floor on a radius or a sum that divides: keeps a fully degenerate input from
#: becoming ``0/0``, and a radius at it cancels out of the gradient.
_MIN_NORM = 1e-15

__all__ = [
    "floor_at",
    "normalize_l2",
    "pow2_divisor",
    "safe_asinh",
    "safe_divide",
    "safe_hypot",
    "safe_norm",
    "safe_root",
    "scaled_norm",
    "relative_l2_norm_ratio",
]


def _normalize_weights(weights: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Scale non-negative weights by a power of two so sums never underflow or overflow.

    Args:
        weights: Floating-point non-negative weight array.

    Returns:
        Tuple ``(scaled_weights, weight_sum, has_weight)``.
    """
    zero = weights.dtype.type(0.0)
    w_divisor = pow2_divisor(jnp.max(jnp.abs(weights)))
    w_scaled = weights / w_divisor
    w_sum = jnp.sum(w_scaled)
    return w_scaled, w_sum, w_sum > zero


@functools.partial(jax.jit, inline=True, static_argnames=("zero_constant", "axis"))
def _scaled_centered(
    values: jax.Array,
    *,
    weights: jax.Array | None = None,
    weight_sum: jax.Array | None = None,
    has_weight: jax.Array | None = None,
    divisor: jax.Array | None = None,
    is_constant: jax.Array | None = None,
    zero_constant: bool = False,
    axis: int | tuple[int, ...] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Scale by a power of two, two-pass centre, and detect exact constant inputs.

    Uses one min/max reduction over active elements to obtain both the power-of-two
    scale ``pow2_divisor(max(|max|, |min|))`` and the exact constancy predicate
    ``(max * inv_scale) - (min * inv_scale) == 0`` (exact for finite equal inputs
    and ``False`` for ``Inf`` and ``NaN`` without calling ``jnp.isfinite``), then
    applies the corrected two-pass algorithm (Chan, Golub & LeVeque 1983) to remove
    residual mean rounding error under large offsets or near-constant inputs. When
    both ``divisor`` and ``is_constant`` are already known by the caller, no min/max
    pass is performed.

    Keeping both the min/max scaling pass and the second centring pass adds compiled CPU
    cost over a single-pass unscaled mean (measured on ``r_squared`` with
    ``compare_calls``, CPU float32 ``jit``: 19.9 us vs 11.9 us at 10,000 elements and
    1,191 us vs 208 us at 1,000,000 elements), because dropping the second centring pass
    degrades float32 variance relative error by 267x (1.36e-8 to 3.63e-6) and skewness
    absolute error by 54,000x (1.05e-7 to 5.70e-3) on ``0.3 + 1e-5 * N(0, 1)`` at
    1,000,000 elements, while dropping the min/max pass loses overflow/underflow scaling
    and exact constancy detection.

    Args:
        values: Floating-point array (already substituted for excluded elements if
            ``weights`` is provided).
        weights: Optional already-scaled non-negative weights matching ``values.shape``.
        weight_sum: Precomputed sum of ``weights`` when ``weights`` is provided.
        has_weight: Boolean scalar indicating ``weight_sum > 0`` when weighted.
        divisor: Optional externally supplied power-of-two divisor (for example a
            joint scale shared by two inputs in concordance correlation).
        is_constant: Optional precomputed exact constancy mask matching the reduced
            shape; skips the min/max pass when supplied together with ``divisor``.
        zero_constant: If ``True``, replace ``centered`` elements with exact zero
            where ``is_constant`` holds (needed when constant and non-constant
            slices are pooled together); callers reducing a single slice mask the
            scalar reduction with ``is_constant`` instead.
        axis: Reduction axis or axes; ``None`` reduces all elements.

    Returns:
        Tuple ``(centered, mean_scaled, divisor, is_constant)`` where ``centered``
        holds the scaled two-pass centred residuals, ``mean_scaled`` is the
        two-pass mean in the scaled units, ``divisor`` is the power-of-two scale,
        and ``is_constant`` is the exact constancy mask.
    """
    dtype = values.dtype
    zero = dtype.type(0.0)
    one = dtype.type(1.0)
    if weights is None:
        if divisor is None or is_constant is None:
            hi = jnp.max(values, axis=axis, keepdims=True)
            lo = jnp.min(values, axis=axis, keepdims=True)
            scale = (
                pow2_divisor(jnp.maximum(jnp.abs(hi), jnp.abs(lo))) if divisor is None else divisor
            )
            inv_scale = one / scale
            const = (
                ((hi * inv_scale) - (lo * inv_scale) == zero)
                if is_constant is None
                else is_constant
            )
        else:
            const = is_constant
            scale = divisor
            inv_scale = one / scale
        scaled = values * inv_scale
        mean1 = jnp.mean(scaled, axis=axis, keepdims=True)
        r1 = scaled - mean1
        mean2 = jnp.mean(r1, axis=axis, keepdims=True)
        diff = r1 - mean2
        centered = jnp.where(const, zero, diff) if zero_constant else diff
        mean_scaled = mean1 + mean2
        return centered, mean_scaled, scale, const

    w_sum = jnp.sum(weights, axis=axis, keepdims=True) if weight_sum is None else weight_sum
    active_any = (w_sum > zero) if has_weight is None else has_weight
    if divisor is None or is_constant is None:
        active = weights > zero
        inf = jnp.asarray(jnp.inf, dtype=dtype)
        hi = jnp.max(jnp.where(active, values, -inf), axis=axis, keepdims=True)
        lo = jnp.min(jnp.where(active, values, inf), axis=axis, keepdims=True)
        max_abs = jnp.where(active_any, jnp.maximum(jnp.abs(hi), jnp.abs(lo)), zero)
        scale = pow2_divisor(max_abs) if divisor is None else divisor
        inv_scale = one / scale
        const = (
            (active_any & ((hi * inv_scale) - (lo * inv_scale) == zero))
            if is_constant is None
            else is_constant
        )
    else:
        const = is_constant
        scale = divisor
        inv_scale = one / scale
    scaled = values * inv_scale
    safe_w_sum = jnp.where(active_any, w_sum, one)
    mean1 = jnp.sum(weights * scaled, axis=axis, keepdims=True) / safe_w_sum
    r1 = scaled - mean1
    mean2 = jnp.sum(weights * r1, axis=axis, keepdims=True) / safe_w_sum
    diff = r1 - mean2
    centered = jnp.where(const, zero, diff) if zero_constant else diff
    mean_scaled = mean1 + mean2
    return centered, mean_scaled, scale, const


def normalize_l2(
    values: jax.Array,
    *,
    axis: int = -1,
) -> jax.Array:
    """Scale-invariant L2 unit-vector normalization along ``axis``.

    Multiplies ``values`` by the exact reciprocal of :func:`substrax.math.pow2_divisor`
    of the per-slice maximum magnitude before computing :func:`substrax.math.safe_norm`,
    so tiny (``1e-30``) and huge (``3.3e38``) vectors normalize to exact unit length
    without squaring underflow or overflow. Exact zero slices return zeros with finite
    zero gradient; non-finite slices propagate ``NaN`` rather than collapsing to zero.

    Args:
        values: Floating-point array to normalize.
        axis: Axis along which to compute each vector's L2 norm.

    Returns:
        Unit-normalized array with the same shape and dtype as ``values``.
    """
    dtype = values.dtype
    zero = dtype.type(0.0)
    one = dtype.type(1.0)
    divisor = pow2_divisor(jnp.max(jnp.abs(values), axis=axis, keepdims=True))
    scaled = values * (one / divisor)
    norm = safe_norm(scaled, axis=axis, keepdims=True)
    # Test != 0 rather than > 0 so NaN flows through the non-zero branch and propagates;
    # adding (norm - norm) propagates Inf across the whole slice as NaN at zero finite cost.
    nonzero = norm != zero
    safe_denom = jnp.where(nonzero, norm, one)
    return jnp.where(nonzero, scaled / safe_denom + (norm - norm), zero)


@functools.partial(jax.jit, inline=True, static_argnames=("axis",))
def relative_l2_norm_ratio(
    predictions: jax.Array,
    targets: jax.Array,
    *,
    axis: int | tuple[int, ...] | None = None,
) -> jax.Array:
    """Scale-independent ``||predictions - targets||_2 / ||targets||_2`` with ``NaN`` at zero.

    Forms the halved difference ``predictions * 0.5 - targets * 0.5`` (exact for normal
    numbers above ``2 * finfo.tiny`` and finite even when inputs approach ``finfo.max``)
    and delegates to :func:`substrax.math.scaled_norm_ratio` (LAPACK ``xLASSQ`` pair
    representation with exponent-space ratio and analytic ``custom_jvp``), then multiplies
    by ``2.0``. Returns ``NaN`` with exact zero gradient when ``||targets||_2 == 0``. As
    documented on :func:`substrax.math.scaled_norm_ratio`, ratios strictly below
    ``finfo(work_dtype).tiny`` flush to ``0.0`` under JAX's ``jnp.ldexp``.

    Args:
        predictions: Floating-point prediction array.
        targets: Floating-point target array matching ``predictions.shape``.
        axis: Axis or axes to reduce for each norm; ``None`` reduces all elements.

    Returns:
        Relative L2 norm ratio array, with ``NaN`` where ``||targets||_2 == 0``.
    """
    half = targets.dtype.type(0.5)
    return targets.dtype.type(2.0) * scaled_norm_ratio(
        predictions * half - targets * half, targets, axis=axis
    )


def _shape_mismatch_message(predictions: jax.Array, targets: jax.Array) -> str:
    """The message refusing two inputs whose shapes differ, in the one wording every metric uses.

    Built only when a check fails: each site compares ``.shape`` of the arrays it has already
    converted, so a passing check costs two attribute reads and no Python frame, and the
    wording still lives in one place.

    Args:
        predictions: The first input, converted.
        targets: The second input, converted.

    Returns:
        The message for the ``ValueError``.
    """
    return f"Shape mismatch: predictions {predictions.shape} vs targets {targets.shape}"


def _prepare_arrays(
    predictions: ArrayLike, targets: ArrayLike, *, dtype: DTypeLike | None = None
) -> tuple[jax.Array, jax.Array]:
    """Convert predictions and targets to JAX arrays, then refuse different shapes.

    The standard preamble for regression, calibration, and similar metrics: each input is
    converted once and the check compares the converted arrays.

    Args:
        predictions: Predicted values.
        targets: Ground truth values.
        dtype: The dtype to convert to, or ``None`` to keep the inputs' own.

    Returns:
        Tuple of (predictions_array, targets_array) as JAX arrays.

    Raises:
        ValueError: If shapes do not match.
    """
    predictions_array = jnp.asarray(predictions, dtype=dtype)
    targets_array = jnp.asarray(targets, dtype=dtype)
    if predictions_array.shape != targets_array.shape:
        raise ValueError(_shape_mismatch_message(predictions_array, targets_array))
    return predictions_array, targets_array


def _prepare_class_arrays(
    predictions: ArrayLike, targets: ArrayLike
) -> tuple[jax.Array, jax.Array]:
    """Validate shapes and convert to int32 class index arrays.

    Standard preamble for classification, segmentation, and clustering
    metrics that operate on discrete class labels.

    Args:
        predictions: Predicted class labels.
        targets: Ground truth class labels.

    Returns:
        Tuple of (predictions_array, targets_array) as int32 JAX arrays.

    Raises:
        ValueError: If shapes do not match.
    """
    predictions_array = jnp.asarray(predictions)
    targets_array = jnp.asarray(targets)
    if predictions_array.shape != targets_array.shape:
        raise ValueError(_shape_mismatch_message(predictions_array, targets_array))
    return predictions_array.astype(jnp.int32), targets_array.astype(jnp.int32)


def dense_labels(labels: ArrayLike, num_labels: int | None) -> tuple[jax.Array, int]:
    """Labels as ids ``0..k-1``, and ``k``: labels are names, so their values carry no order.

    With ``num_labels`` given, ``labels`` are taken as ids in ``[0, num_labels)`` and ``k`` is
    that static count, so a metric built on it traces; ids with no member are empty. With
    ``None``, the distinct values are renumbered in sorted order and counted from the data,
    which runs only eagerly (the count is a shape).

    Args:
        labels: Integer labels.
        num_labels: The number of ids, or None to count the distinct labels.

    Returns:
        The ids and their count.
    """
    ids = jnp.asarray(labels, dtype=jnp.int32)
    if num_labels is not None:
        return ids, num_labels
    values, inverse = jnp.unique(ids, return_inverse=True)
    return inverse.reshape(ids.shape), int(values.shape[0])


def label_masks(
    labels: ArrayLike, num_labels: int | None, *, dtype: DTypeLike = jnp.float32
) -> tuple[jax.Array, jax.Array]:
    """One-hot membership of each label id, ``(k, n)`` as floats, and each id's size ``(k,)``.

    Ids come from :func:`dense_labels`: ``num_labels`` given traces, None counts eagerly.

    Args:
        labels: Integer labels, shape ``(n,)``.
        num_labels: The number of ids, or None to count the distinct labels.
        dtype: Floating dtype for the returned membership masks and group sizes.

    Returns:
        The membership masks and the members per id; an unused id has size 0.
    """
    return label_membership(*dense_labels(labels, num_labels), dtype=dtype)


def label_membership(
    ids: jax.Array, count: int, *, dtype: DTypeLike = jnp.float32
) -> tuple[jax.Array, jax.Array]:
    """One-hot membership of ids already from :func:`dense_labels`, and each id's size.

    For a caller that also needs the ids, to check their shape against another input, so the
    labels are converted once.

    Args:
        ids: Label ids ``0..count-1``, shape ``(n,)``.
        count: The number of ids.
        dtype: Floating dtype for the returned membership masks and group sizes.

    Returns:
        The membership masks ``(count, n)`` as floats and the members per id ``(count,)``.
    """
    masks = (ids[None, :] == jnp.arange(count)[:, None]).astype(dtype)
    return masks, jnp.sum(masks, axis=1)


def safe_log(x: ArrayLike, *, eps: float | None = _EPSILON) -> jax.Array:
    """Logarithm guarded against zero/negative inputs via :func:`substrax.math.safe_log`.

    When ``eps`` is a positive floor (default ``1e-8``), clamps inputs to
    ``[eps, inf)`` before delegating to :func:`substrax.math.safe_log` so
    divergences and cross-entropies penalize zero predicted mass consistently.
    When ``eps`` is ``None`` or ``0.0``, delegates directly for zero-bias
    ``log(x)`` with finite zero derivative at ``x == 0``.

    Args:
        x: Input array or scalar.
        eps: Optional minimum value to clamp to before log.

    Returns:
        Guarded natural logarithm as a JAX array.
    """
    if eps is None or eps == 0.0:
        return _substrax_safe_log(x)
    arr = jnp.asarray(x)
    floor = (
        max(float(eps), float(jnp.finfo(arr.dtype).tiny))
        if jnp.issubdtype(arr.dtype, jnp.floating)
        else float(eps)
    )
    return _substrax_safe_log(jnp.maximum(arr, floor))


# Ensemble forecasts are (samples, members) with at least two members.
_ENSEMBLE_NDIM = 2
# A matrix of records or features: (n_samples, n_features).
_FEATURE_MATRIX_NDIM = 2
# A batch of series: (batch, sequence, features).
_SERIES_NDIM = 3
# Feature correlations need at least two features.
_MIN_CORRELATED_FEATURES = 2
_MIN_ENSEMBLE_MEMBERS = 2
_MULTIVARIATE_ENSEMBLE_NDIM = 3


def _promote_working_float(*arrays: jax.Array) -> tuple[jax.Array, ...]:
    """Promote converted JAX arrays to a common floating dtype of at least ``float32``.

    Delegates to :func:`substrax.math.working_float_dtype`: narrow floating-point
    (``float16``, ``bfloat16``), integer, and boolean arrays compute in ``float32`` so
    reductions and pairwise scores avoid half-precision loss without silently widening
    to ``float64`` under ``jax.enable_x64(True)``, while keeping explicit ``float32``
    inputs in ``float32`` and preserving ``float64`` when ``jax.enable_x64(True)`` is
    active.

    Args:
        *arrays: One or more converted JAX arrays.

    Returns:
        Tuple of JAX arrays cast to their promoted working floating dtype.
    """
    dtype = working_float_dtype(*arrays)
    return tuple(arr if arr.dtype == dtype else arr.astype(dtype) for arr in arrays)


def _cast_forecast_pair(predictions: ArrayLike, targets: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """Convert forecast predictions and targets to their joint working floating-point dtype."""
    pred, target = _promote_working_float(jnp.asarray(predictions), jnp.asarray(targets))
    return pred, target


def _per_sample_pow2_divisor(*arrays: jax.Array) -> jax.Array:
    """Exact normal per-sample power-of-two divisor with normal reciprocal.

    Delegates to :func:`substrax.math.pow2_divisor` over the per-sample maximum magnitude of
    ``arrays`` so dividing inputs by ``divisor`` and scaling 1-homogeneous scores back by
    ``divisor`` shifts only IEEE-754 exponents across the entire finite range without mantissa
    rounding error, unscaled threshold bands, or subnormal reciprocals under XLA broadcast
    division.

    Args:
        *arrays: Floating-point JAX arrays sharing leading sample dimension ``n_samples``.

    Returns:
        Positive normal power-of-two vector of shape ``(n_samples,)`` with ``stop_gradient``.
    """
    n_samples = arrays[0].shape[0]
    max_abs = jnp.max(jnp.abs(arrays[0].reshape(n_samples, -1)), axis=1)
    for arr in arrays[1:]:
        max_abs = jnp.maximum(max_abs, jnp.max(jnp.abs(arr.reshape(n_samples, -1)), axis=1))
    return pow2_divisor(max_abs)


def _prepare_ensemble_arrays(
    predictions: ArrayLike, targets: ArrayLike
) -> tuple[jax.Array, jax.Array]:
    """Validate and convert an ensemble forecast and its targets.

    Args:
        predictions: Forecast ensemble with shape ``(n_samples, n_members)``.
        targets: Observed targets with shape ``(n_samples,)``; a scalar is accepted
            for a single sample.

    Returns:
        Tuple of floating-point JAX arrays ``(predictions, targets)`` in at least
        ``float32``, preserving ``float64`` when ``jax.enable_x64(True)`` is active.

    Raises:
        ValueError: If the ensemble is not two-dimensional with at least two
            members, or the targets do not match its sample count.
    """
    pred, target = _cast_forecast_pair(predictions, targets)
    if pred.ndim != _ENSEMBLE_NDIM:
        msg = f"predictions must be 2-dimensional, got shape {pred.shape}"
        raise ValueError(msg)
    if pred.shape[1] < _MIN_ENSEMBLE_MEMBERS:
        msg = f"predictions must contain at least two ensemble members, got {pred.shape[1]}"
        raise ValueError(msg)
    if target.ndim == 0:
        target = target[None]
    if target.ndim != 1:
        msg = f"targets must be scalar or 1-dimensional, got shape {target.shape}"
        raise ValueError(msg)
    if pred.shape[0] != target.shape[0]:
        msg = (
            "predictions and targets must have matching sample count: "
            f"{pred.shape[0]} != {target.shape[0]}"
        )
        raise ValueError(msg)
    return pred, target


def _prepare_multivariate_ensemble_arrays(
    predictions: ArrayLike, targets: ArrayLike
) -> tuple[jax.Array, jax.Array]:
    """Validate and convert a multivariate ensemble forecast and its targets.

    Args:
        predictions: Ensemble with shape ``(n_samples, n_members, n_outputs)``.
        targets: Observed targets with shape ``(n_samples, n_outputs)``.

    Returns:
        Tuple of floating-point JAX arrays ``(predictions, targets)`` preserving
        ``float64`` when ``jax.enable_x64(True)`` is active.

    Raises:
        ValueError: If the shapes are not ``(n, m, d)`` and ``(n, d)`` with at
            least two members.
    """
    pred, target = _cast_forecast_pair(predictions, targets)
    if pred.ndim != _MULTIVARIATE_ENSEMBLE_NDIM:
        msg = f"predictions must be 3-dimensional (samples, members, outputs), got {pred.shape}"
        raise ValueError(msg)
    if pred.shape[1] < _MIN_ENSEMBLE_MEMBERS:
        msg = f"predictions must contain at least two ensemble members, got {pred.shape[1]}"
        raise ValueError(msg)
    if target.shape != (pred.shape[0], pred.shape[2]):
        msg = (
            f"targets must have shape (n_samples, n_outputs) = {(pred.shape[0], pred.shape[2])}, "
            f"got {target.shape}"
        )
        raise ValueError(msg)
    return pred, target


_REDUCTIONS = ("none", "mean", "sum", "batch_sum")


def sample_weights(
    mask: ArrayLike | None,
    weights: ArrayLike | None,
    shape: tuple[int, ...],
    *,
    dtype: DTypeLike | None = None,
) -> jax.Array:
    """Fold a mask and per-element weights into the single weight vector both mean.

    The semantics :func:`reduce_values` documents, made available to statistics that cannot
    reduce through it. A mask excludes an element by giving it zero weight, which is exactly
    what "contributes nothing to a sum and is not counted in a mean" means, so one weight
    vector expresses both and no statistic has to handle them separately.

    Traceable: the ``None`` checks are on static arguments and resolve at trace time, so the
    result works under ``jit``, ``vmap`` and ``grad``, gradients with respect to ``weights``
    included.

    Args:
        mask: Elements to keep (boolean, broadcastable), or ``None`` for all.
        weights: Element weights (broadcastable), or ``None`` for unit weights.
        shape: Shape the weights must broadcast to.
        dtype: Optional floating-point dtype for the folded weight vector.

    Returns:
        One weight array of shape ``shape``, zero wherever the mask excludes.
    """
    combined = (
        jnp.ones(shape, dtype=dtype)
        if weights is None
        else jnp.broadcast_to(jnp.asarray(weights, dtype=dtype), shape)
    )
    if mask is None:
        return combined
    return jnp.where(
        jnp.broadcast_to(as_bool_mask(mask), shape),
        combined,
        jnp.zeros((), dtype=combined.dtype),
    )


def weighted_mean(values: ArrayLike, weights: ArrayLike) -> jax.Array:
    """The scale-invariant weighted mean ``sum(w * x) / sum(w)``.

    Scales both ``values`` and ``weights`` by exact powers of two before summing
    so large values and tiny weights neither overflow nor suffer epsilon bias,
    returning ``NaN`` with finite zero gradient when weights sum to zero.

    Args:
        values: Values to average.
        weights: Weights, broadcastable to ``values``.

    Returns:
        The weighted mean as a scalar array, or ``NaN`` if weights sum to zero.
    """
    w = jnp.asarray(weights)
    vals = jnp.asarray(values)
    out_dtype = working_float_dtype(vals.dtype, w.dtype)
    w_f = w if w.dtype == out_dtype else w.astype(out_dtype)
    vals_f = vals if vals.dtype == out_dtype else vals.astype(out_dtype)
    w_s, w_sum, has_weight = _normalize_weights(w_f)
    x_divisor = pow2_divisor(jnp.max(jnp.abs(vals_f)))
    safe_w_sum = jnp.where(has_weight, w_sum, out_dtype.type(1.0))
    mean_val = (jnp.sum(w_s * (vals_f / x_divisor)) / safe_w_sum) * x_divisor
    return nan_when_false(has_weight, mean_val)


def nan_when_empty(value: jax.Array, weights: jax.Array) -> jax.Array:
    """A statistic's ``value``, or ``NaN`` where ``weights`` select nothing.

    A statistic over no observations is undefined, and ``NaN`` is how numpy, scipy,
    scikit-learn, xarray and R report one, which keeps an empty evaluation visible instead
    of reading as a measurement. That is the metric read-out's role; a loss reduction
    (:func:`reduce_values`) returns ``0.0`` for the same selection, so a differentiated
    objective stays finite. ``jnp.where`` selects around a finite ``value``, so the
    gradient stays finite too, and the emptiness test is a reduction rather than a Python
    branch, so it survives ``jit`` and ``vmap``.

    Args:
        value: The statistic, computed from the folded weights.
        weights: The folded weight vector the statistic was computed with.

    Returns:
        ``value`` where the weights sum to more than zero, ``NaN`` elsewhere.
    """
    return nan_when_false(jnp.sum(weights) > 0.0, value)


@jax.jit(inline=True)
def _unweighted_r_squared(predictions: jax.Array, targets: jax.Array) -> jax.Array:
    """Compiled unweighted coefficient of determination preserving two-pass scaling."""
    dtype = working_float_dtype(predictions.dtype, targets.dtype)
    p = predictions if predictions.dtype == dtype else predictions.astype(dtype)
    t = targets if targets.dtype == dtype else targets.astype(dtype)
    one = dtype.type(1.0)
    t_centered, _, t_divisor, t_const = _scaled_centered(t)
    inv_divisor = one / t_divisor
    diff_scaled = p * inv_divisor - t * inv_divisor
    ss_res = jnp.mean(jnp.square(diff_scaled))
    ss_tot = jnp.mean(jnp.square(t_centered))
    valid = (~t_const.reshape(())) & (ss_tot > dtype.type(0.0))
    safe_tot = jnp.where(valid, ss_tot, one)
    return nan_when_false(valid, one - ss_res / safe_tot)


@jax.jit(inline=True)
def _weighted_r_squared(p: jax.Array, t: jax.Array, w: jax.Array) -> jax.Array:
    """Compiled weighted coefficient of determination after excluded substitution."""
    dtype = t.dtype
    one = dtype.type(1.0)
    w_s, w_sum, has_weight = _normalize_weights(w)
    t_centered, _, t_divisor, t_const = _scaled_centered(
        t, weights=w_s, weight_sum=w_sum, has_weight=has_weight
    )
    inv_divisor = one / t_divisor
    diff_scaled = p * inv_divisor - t * inv_divisor
    ss_res = jnp.sum(w_s * jnp.square(diff_scaled))
    ss_tot = jnp.sum(w_s * jnp.square(t_centered))
    valid = has_weight & (~t_const.reshape(())) & (ss_tot > dtype.type(0.0))
    safe_tot = jnp.where(valid, ss_tot, one)
    return nan_when_false(valid, one - ss_res / safe_tot)


def coefficient_of_determination(
    predictions: jax.Array,
    targets: jax.Array,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> jax.Array:
    """``1 - SS_res / SS_tot``, the one place this package computes R-squared.

    Lives here rather than in :mod:`calibrax.metrics.functional.regression` because three
    callers need it and two of them are in other modules: ``r_squared``,
    ``r_squared_adjusted`` and the fused regression suite. Every module that needs it
    already imports this one, so sharing it adds no dependency edge between siblings.

    **Two paths, chosen at trace time.** With neither ``mask`` nor ``weights`` the sums are
    unweighted and the centre is :func:`jax.numpy.mean`, which is exactly what the three
    former copies computed -- so sharing this function changes no existing result by a
    single bit, measured over 240 cases. Weighting instead through a vector of ones was
    tried and rejected: it shifted the unweighted answer by up to 2.5 float32 ULP and left
    the compiled regression suite 4 fusions larger, all to express "no weights". The
    ``None`` checks are static, as in :func:`sample_weights`, so both paths trace.

    The residual is written ``p - t`` rather than ``t - p`` on purpose. They are bit-equal
    once squared, but the fused regression suite binds ``diff = p - t``, and XLA reuses
    that binding only for the spelling it already has: written the other way round the
    compiled suite grew from 118 fusions to 122. Keeping the spelling is what lets the
    fused path delegate here for free.

    When weights are given, ``SS_tot`` is centred on the **weighted** mean of the targets.
    Weighting both sums while centring on the unweighted mean is the usual error and gives
    a different number; the weighted mean is what
    ``sklearn.metrics.r2_score(sample_weight=...)`` uses.

    A selection with no members reads ``NaN``: a statistic over no observations is
    undefined, as in ``numpy.mean([])``, ``sklearn.metrics.r2_score`` on one sample and
    ``xarray``'s weighted mean over weights summing to zero. That is the metric's role, kept
    apart from a loss reduction's: :func:`reduce_values` returns ``0.0`` for an empty
    selection so a differentiated objective stays finite. The guard keys on the **weight
    sum**, not on ``SS_tot``: constant targets have no variance to explain but are still a
    sample, and keying on ``SS_tot`` would treat them as empty, making a full mask disagree
    with passing no mask at all. ``jnp.where`` selects the ``NaN`` around a finite ratio, so
    the gradient stays finite. Only the weighted branch needs this -- the unweighted branch
    has no mask and so cannot be empty, which is why the fused suite's call is untouched.

    Two passes over the targets, deliberately. The one-pass identity
    ``sum(w t^2) - sum(w) * mean^2`` was measured and rejected: in float32 with targets
    offset by 1e4 it returns 0.9875 where this returns 0.9116 against a float64 truth of
    0.9116, and it is no faster on GPU either (72.1 us against 73.7 us at 4,096 points),
    so it trades accuracy for nothing.

    Args:
        predictions: Predicted values, already converted. Every caller has them from
            :func:`_prepare_arrays`, and converting again is not free on the eager path:
            re-wrapping here cost ``r_squared`` 127 extra Python-level calls per call,
            22% more interpreter work for an identical compiled graph.
        targets: Ground truth values, already converted.
        mask: Elements to keep (boolean, broadcastable), or ``None`` for all.
        weights: Element weights (broadcastable), or ``None`` for unit weights.

    Returns:
        The coefficient of determination as a scalar array.
    """
    if mask is None and weights is None:
        if targets.size == 0:
            return jnp.array(jnp.nan, dtype=working_float_dtype(predictions.dtype, targets.dtype))
        return _unweighted_r_squared(predictions, targets)
    dtype = working_float_dtype(predictions.dtype, targets.dtype)
    p = predictions if predictions.dtype == dtype else predictions.astype(dtype)
    t = targets if targets.dtype == dtype else targets.astype(dtype)
    w = sample_weights(mask, weights, t.shape, dtype=dtype)
    keep = None if mask is None else jnp.broadcast_to(as_bool_mask(mask), t.shape)
    given = None if weights is None else w
    p = substitute_excluded(p, keep, given)
    t = substitute_excluded(t, keep, given)
    return _weighted_r_squared(p, t, w)


def substitute_excluded(
    values: jax.Array, mask: jax.Array | None, weights: jax.Array | None = None
) -> jax.Array:
    """``values`` with every element the mask and weights exclude replaced by zero.

    **A mask alone needs nothing but the mask.** With no weights the excluded elements are
    exactly the ones the mask drops, so this is one ``jnp.where`` on the mask; the
    ``isfinite`` test below exists only for a zero weight, and costs eager dispatch for
    nothing when there is none.

    Applied to the **inputs**, before any arithmetic reads them. That placement is the
    whole point: a zero weight does not neutralise a bad value in a product, because
    ``0 * nan`` is ``nan`` under IEEE 754, so one excluded ``NaN`` poisons an entire
    masked reduction. Substituting afterwards repairs the value and leaves the gradient
    ``NaN``, since :func:`jax.numpy.where` still differentiates the branch it did not
    take -- measured, the post-hoc form returned the correct number with a gradient of
    ``[0.2, nan, -0.2, 0.4]``.

    This is the idiom :func:`safe_root` already documents for the root at zero, quoting
    the JAX FAQ and ``optax.safe_norm``: guard the input with an inner ``where``, select
    with an outer one. Here only the inner half is needed, because the excluded element's
    contribution is zero by construction rather than something to select afterwards.

    **A zero weight and an excluded element are not the same thing**, which is why this takes
    the mask as well as the folded weights. A mask says the element is not an observation, so
    it goes whatever it holds. A zero weight says the observation is present carrying weight
    zero, so its value stays and ``d/dw_i`` remains its contribution -- the element's
    influence, the quantity case-deletion diagnostics and sample-reweighting methods
    differentiate. Substituting it computes that derivative for a point moved to the origin
    and returns ``0``.

    The two cannot be recovered from the folded vector, so they are not folded first. The case
    that forces it is a value that is finite but whose square overflows float32: masking such
    an element has to discard it, and a rule keyed on the folded weight alone leaves it in --
    measured, ``0 * inf`` then makes the *masked* result ``NaN``, so masking stops working.

    A ``NaN`` at a zero weight is still substituted, since ``0 * NaN`` is ``NaN`` and the
    derivative of a ``NaN`` observation is not worth preserving. ``tf.math.multiply_no_nan``
    goes further, returning zero "even if x is NaN or infinite", which would discard the
    weight derivative of every zero-weighted element.

    One cost, and it buys the gradient: a **zero weight** on a finite value whose square
    overflows reads ``NaN``. To discard an element, mask it.

    This is the design Google Research's ``weatherbenchX`` arrived at for the same problem,
    in a domain where missing observations are the norm rather than the exception. Its
    aggregator substitutes before reducing, for the reason named in its own comment::

        # Set masked values to Zero for stat and weights, which will therefore
        # be ignored in mean_statistics(). this is equivalent to multiplying by
        # the mask, but avoids NaN * 0 -> NaN in cases where there are NaNs in
        # masked positions.

    It also records the hazard this function exists to avoid, as a known wart of its own
    unmasked path:
    "even if the input NaNs are outside the binning mask ... the aggregated statistics will
    still be NaN. Use the masking option to avoid this." By contrast ``metrax``, a
    general-purpose JAX metrics library, multiplies (``absolute_error * sample_weights``)
    and carries the hazard -- so the library that had to solve it, did, and the one that did
    not, did not.

    A caller that passes neither argument skips this entirely, by a trace-time branch rather
    than by relying on constant folding. On the weighted path the cost is one extra pass over
    memory per array, and it is small enough that measuring it needs care. Timing the two
    trees in separate processes was rejected on its own control: ``pearson_correlation`` with
    neither parameter compiles to the same HLO either way, 36 fusions in both, and still read
    1.25x at 262,144 elements. Within one process, arms strictly alternating, best of three
    per round over fifteen rounds, the same unchanged function timed twice reads 1.06x, 1.02x
    and 0.96x at 4,096 / 262,144 / 1,048,576 -- so roughly six per cent is this machine's
    floor. Against that, substituting both inputs of ``pearson_correlation`` costs nothing
    measurable at 4,096 (1.02x) and between nothing and about fifteen per cent at the two
    larger sizes: 1.10x and 1.15x on the fastest sample, 1.12x and 1.01x on the median.

    Threading ``where=`` into the reductions instead, as ``optax`` does for
    ``softmax_cross_entropy``, is rejected on correctness, which does not depend on the
    timing: measured, it returns the *right* value, 0.99527 on a fixture with a ``NaN`` at a
    zero-weighted slot, with a gradient of ``[nan, nan, nan, nan]``. The value passes through
    the arithmetic before the reduction skips it, so the derivative is already poisoned. It is
    also never the faster of the two -- 1.14x and 1.47x against the unguarded form at the same
    two sizes -- but that is not why it is not used here.

    Every argument arrives converted, as every caller already holds it: converting an array
    again is eager dispatch for nothing, and two inputs substituted twice each was most of
    what a masked ``relative_l2_error`` cost beyond its unmasked form.

    Args:
        values: The array to neutralise, converted.
        mask: Elements to keep, a boolean array that broadcasts to ``values`` (no larger),
            or ``None``. Needed separately from ``weights``: a masked element goes whatever
            it holds, where a zero-weighted one keeps a finite value.
        weights: The folded weight vector, zero wherever an element is excluded, when the
            caller was given weights; ``None`` when only a mask was given.

    Returns:
        ``values`` with the excluded elements set to zero.
    """
    if weights is None:
        return values if mask is None else jnp.where(mask, values, values.dtype.type(0))
    # A zero weight alone is no reason to substitute: the element is an observation
    # carrying weight zero, and `d/dw_i` there is its contribution. Only a value that
    # would survive the multiply as a NaN has to go.
    drop = (weights == weights.dtype.type(0)) & ~jnp.isfinite(values)
    if mask is not None:
        drop = drop | ~mask
    return jnp.where(drop, values.dtype.type(0), values)


def _validate_per_sample_shape(
    given: jax.Array,
    *,
    label: str,
    sample_shape: tuple[int, ...],
    field_shape: tuple[int, ...],
) -> None:
    """Refuse ``mask`` or ``weights`` not dimensioned as ``()`` or ``sample_shape``.

    Args:
        given: Converted ``mask`` or ``weights`` array.
        label: Parameter name (``"mask"`` or ``"weights"``) for the error message.
        sample_shape: Leading sample axes shape (for example ``(n_samples,)``).
        field_shape: Shape of the primary sample-indexed input array.

    Raises:
        ValueError: If ``given.shape`` is neither ``()`` nor ``sample_shape``.
    """
    if given.shape not in {(), sample_shape}:
        msg = (
            f"{label} must be per sample: shape {sample_shape} or scalar, got {given.shape}. "
            f"This metric reduces to one value per sample, so its {label} is "
            f"dimensioned against the sample axis, not against {field_shape}."
        )
        raise ValueError(msg)


def sample_keep_mask(  # noqa: DOC502  # raised by _validate_per_sample_shape
    *arrays: jax.Array,
    mask: ArrayLike | None,
    weights: ArrayLike | None,
    sample_shape: tuple[int, ...] | None = None,
) -> jax.Array | None:
    """Compute the boolean per-sample keep mask for :func:`sanitize_sample_inputs`.

    Returns ``None`` when neither ``mask`` nor ``weights`` is supplied (no
    sanitization needed), or a boolean array of shape ``sample_shape`` that is
    ``True`` for every active or finite zero-weighted sample and ``False`` for
    masked or non-finite zero-weighted samples.

    Args:
        *arrays: One or more floating-point JAX arrays sharing leading ``sample_shape``.
        mask: Per-sample mask of shape ``sample_shape`` or scalar, or ``None``.
        weights: Per-sample weights of shape ``sample_shape`` or scalar, or ``None``.
        sample_shape: Leading sample dimensions; defaults to ``(arrays[0].shape[0],)``.

    Returns:
        Boolean keep mask of shape ``sample_shape``, or ``None`` if no sanitization applies.

    Raises:
        ValueError: If ``mask`` or ``weights`` is neither scalar nor ``sample_shape``.
    """
    resolved_shape = (arrays[0].shape[0],) if sample_shape is None else sample_shape
    field_shape = arrays[0].shape
    keep = None if mask is None else as_bool_mask(mask)
    if keep is not None:
        _validate_per_sample_shape(
            keep, label="mask", sample_shape=resolved_shape, field_shape=field_shape
        )
    if weights is None:
        if keep is None:
            return None
        return keep if keep.shape == resolved_shape else jnp.broadcast_to(keep, resolved_shape)
    scale = jnp.asarray(weights)
    _validate_per_sample_shape(
        scale, label="weights", sample_shape=resolved_shape, field_shape=field_shape
    )
    folded_w = sample_weights(keep, scale, resolved_shape)
    n_flat = 1
    for dim in resolved_shape:
        n_flat *= dim
    rows_finite = jnp.ones((n_flat,), dtype=bool)
    for arr in arrays:
        rows_finite = rows_finite & jnp.all(jnp.isfinite(arr.reshape(n_flat, -1)), axis=1)
    keep_samples = (folded_w != folded_w.dtype.type(0)) | rows_finite.reshape(resolved_shape)
    if keep is not None:
        keep_samples = keep_samples & jnp.broadcast_to(keep, resolved_shape)
    return keep_samples


def sanitize_sample_inputs(  # noqa: DOC502  # raised by sample_keep_mask
    *arrays: jax.Array,
    mask: ArrayLike | None,
    weights: ArrayLike | None,
    sample_shape: tuple[int, ...] | None = None,
) -> tuple[jax.Array, ...]:
    """Atomically neutralize excluded sample slices across coupled per-sample arrays.

    Validates that ``mask`` and ``weights`` have shape ``()`` or ``sample_shape`` (defaulting
    to ``(arrays[0].shape[0],)``) and applies the same zero-weight exclusion policy as
    :func:`substitute_excluded` and :func:`excluded_difference` jointly across coupled
    forecast and target slices:

    - A masked sample (``mask == False``) is zeroed across all ``arrays`` unconditionally,
      with no finiteness scan when ``weights is None``.
    - A zero-weighted unmasked sample (``w_i == 0``) is zeroed across every array together if
      and only if any entry in sample ``i`` is non-finite (``NaN`` or ``Inf``), preventing
      ``0 * NaN`` or a fabricated partial observation while keeping every finite sample intact
      so ``d/dw_i`` equals the observation's exact influence (Lam et al. 2023; Rasp et al.
      2024). As in :func:`excluded_difference`, callers of squared-term scores whose finite
      values would overflow when squared should exclude those samples via ``mask``.
    - Passing neither ``mask`` nor ``weights`` returns ``arrays`` unchanged.

    Args:
        *arrays: One or more floating-point JAX arrays sharing leading ``sample_shape``.
        mask: Per-sample mask of shape ``sample_shape`` or scalar, or ``None``.
        weights: Per-sample weights of shape ``sample_shape`` or scalar, or ``None``.
        sample_shape: Leading sample dimensions; defaults to ``(arrays[0].shape[0],)``.

    Returns:
        Tuple of sanitized arrays with each input's original ``dtype`` preserved.

    Raises:
        ValueError: If ``mask`` or ``weights`` is neither scalar nor ``sample_shape``.
    """
    keep_samples = sample_keep_mask(*arrays, mask=mask, weights=weights, sample_shape=sample_shape)
    if keep_samples is None:
        return arrays
    resolved_shape = keep_samples.shape
    sample_ndim = len(resolved_shape)
    return tuple(
        substitute_excluded(
            arr, keep_samples.reshape(resolved_shape + (1,) * (arr.ndim - sample_ndim))
        )
        for arr in arrays
    )


def excluded_difference(
    predictions: jax.Array,
    targets: jax.Array,
    *,
    mask: ArrayLike | None,
    weights: ArrayLike | None,
) -> jax.Array:
    """``predictions - targets``, with every element the mask and weights exclude set to zero.

    For the element-wise losses, which read their inputs only through this difference:
    ``mse``, ``mae``, ``huber_loss`` and ``charbonnier_loss``, with ``rmse`` through
    ``mse``. A caller passing neither argument gets the plain difference and no extra work.

    **One selection, on the difference.** The ``NaN`` hazard sits in the first non-linear
    operation after it -- the square, the absolute value, Huber's and Charbonnier's kernels --
    whose derivative at a ``NaN`` is ``NaN``; the subtraction's derivative is constant. So
    zeroing the difference before that operation keeps both the value and the gradient
    finite, and costs one ``jnp.where`` where substituting each input costs two. On the CPU
    backend XLA runs the reduction as an XNNPACK custom fusion that takes no select, so each
    selection before it is a pass over memory of its own.

    **A mask alone needs nothing but the mask.** With no weights, the excluded elements are
    exactly the ones the mask drops. With weights, a zero weight and an excluded element are
    not the same thing: a mask says the element is not an observation, so it goes whatever it
    holds; a zero weight says the observation is present carrying weight zero, so a finite
    difference stays and ``d/dw_i`` remains its contribution. Only a non-finite difference at
    a zero weight goes, since ``0 * nan`` is ``nan``. One cost buys that gradient: a zero
    weight on a finite difference whose square overflows reads ``NaN``. To discard an
    element, mask it.

    Substitution belongs here, before the element-wise values exist, rather than in
    :func:`reduce_values`: by then a ``NaN`` has reached the derivative, and ``0 *
    dvalues/dp`` is ``NaN`` when ``dvalues/dp`` is, so guarding the reduction repairs the
    number and leaves the gradient poisoned. Both arrays must already be :class:`jax.Array`,
    which every caller has from :func:`_prepare_arrays` one line earlier; converting again is
    not free on the eager path, where no compilation absorbs it.

    Args:
        predictions: Predicted values, already converted.
        targets: Ground truth values, already converted, the same shape.
        mask: Elements to keep (boolean, broadcastable), or ``None``.
        weights: Element weights (broadcastable), or ``None``.

    Returns:
        The difference, with excluded elements zero.
    """
    difference = predictions - targets
    if weights is None:
        if mask is None:
            return difference
        keep = jnp.broadcast_to(as_bool_mask(mask), difference.shape)
        return jnp.where(keep, difference, difference.dtype.type(0))
    w_arr = jnp.broadcast_to(jnp.asarray(weights), difference.shape)
    zero_weight = w_arr == w_arr.dtype.type(0)
    drop = zero_weight & ~jnp.isfinite(difference)
    if mask is not None:
        drop = drop | ~jnp.broadcast_to(as_bool_mask(mask), difference.shape)
    return jnp.where(drop, difference.dtype.type(0), difference)


def reduce_values(
    values: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
    axis: int | tuple[int, ...] | None = None,
) -> jax.Array:
    """Reduce element-wise loss values under an optional mask and weights.

    Every loss in the functional tier reduces through this one function, so a mask,
    weights, a reduction and an axis mean the same thing everywhere:

    - ``mask`` (boolean, broadcastable to ``values``) excludes elements: they contribute
      nothing to a sum and are not counted in a mean;
    - ``weights`` (broadcastable to ``values``) scale elements, and a mean is the weighted
      mean ``sum(w * x) / sum(w)`` over the unmasked elements;
    - ``reduction`` is ``"none"`` (element-wise, masked elements are 0), ``"mean"``,
      ``"sum"`` or ``"batch_sum"`` (sum over the non-batch axes, mean over the leading
      batch axis; ``axis`` is ignored);
    - ``axis`` restricts ``"mean"`` and ``"sum"`` to the given axes.

    A mean over no unmasked element (an all-false mask, or weights that sum to zero) is
    ``0.0``: one documented, finite result, so a caller that treats an empty selection as
    an error can check the mask at the host boundary instead of finding a NaN later.

    Args:
        values: Element-wise loss values.
        mask: Elements to keep, or ``None`` for all of them.
        weights: Element weights, or ``None`` for unit weights.
        reduction: One of ``"none"``, ``"mean"``, ``"sum"``, ``"batch_sum"``.
        axis: Axis or axes for ``"mean"`` and ``"sum"``.

    Returns:
        The reduced value(s).

    Raises:
        ValueError: If ``reduction`` is not one of the supported modes.
    """
    if reduction not in _REDUCTIONS:
        msg = f"Unknown reduction: {reduction!r}. Use one of {_REDUCTIONS}."
        raise ValueError(msg)
    values = jnp.asarray(values)
    if mask is None and weights is None:
        # The plain reductions: no scale array, no guarded division, so a loss without a
        # mask or weights costs what the bare formula costs.
        return _plain_reduction(values, reduction, axis)
    scale = (
        jnp.ones_like(values)
        if weights is None
        else jnp.broadcast_to(jnp.asarray(weights), values.shape)
    )
    if mask is not None:
        scale = jnp.where(as_bool_mask(mask), scale, jnp.zeros_like(scale))
    # No guard here: by the time a loss reaches this point its `values` are already
    # derived from the inputs, so neutralising them would repair the result and leave the
    # gradient NaN -- measured, `0 * dvalues/dp` is NaN when the derivative itself is. Each
    # caller substitutes its own inputs instead, which is the only placement that fixes
    # both. Every call site in this package does so.
    return _scaled_reduction(values * scale, scale, reduction, axis)


def _plain_reduction(
    values: jax.Array, reduction: str, axis: int | tuple[int, ...] | None
) -> jax.Array:
    """Reduce unscaled values."""
    if reduction == "none":
        return values
    if reduction == "sum":
        return jnp.sum(values, axis=axis)
    if reduction == "batch_sum":
        return _batch_sum(values)
    return jnp.mean(values, axis=axis)


def _scaled_reduction(
    scaled: jax.Array, scale: jax.Array, reduction: str, axis: int | tuple[int, ...] | None
) -> jax.Array:
    """Reduce masked or weighted values; a mean divides by the scale that survived the mask."""
    if reduction == "none":
        return scaled
    if reduction == "sum":
        return jnp.sum(scaled, axis=axis)
    if reduction == "batch_sum":
        return _batch_sum(scaled) if scaled.ndim > 1 else _mean_of_scaled(scaled, scale, axis=None)
    return _mean_of_scaled(scaled, scale, axis=axis)


def _batch_sum(values: jax.Array) -> jax.Array:
    """Sum over the non-batch axes, mean over the leading batch axis."""
    if values.ndim <= 1:
        return jnp.mean(values)
    batch = values.shape[0]
    return jnp.mean(jnp.sum(values.reshape(batch, -1), axis=-1))


def _mean_of_scaled(
    scaled: jax.Array, scale: jax.Array, *, axis: int | tuple[int, ...] | None
) -> jax.Array:
    """``sum(scaled) / sum(scale)`` with ``0.0`` where the scale sums to zero."""
    numerator = jnp.sum(scaled, axis=axis)
    denominator = jnp.sum(scale, axis=axis)
    empty = denominator == 0
    # The guarded operand goes inside the select too, so the gradient of the empty
    # branch is finite rather than the derivative of a division by zero.
    safe_denominator = jnp.where(empty, jnp.ones_like(denominator), denominator)
    return jnp.where(empty, jnp.zeros_like(numerator), numerator / safe_denominator)
