"""Associative weighted streaming moments (M1-M4, W2) and covariance (Pebay 2016).

Implements one-pass parallel and streaming accumulation of weighted central moments
up to fourth order (mean, variance, skewness, excess kurtosis, effective sample size)
and weighted pairwise covariance/correlation following Pebay, Terriberry, Kolla &
Bennett (2016), *Computational Statistics* 31(4):1305-1325.

Pure functional states (:class:`MomentsState`, :class:`CovarianceState`) and
associative merges (:func:`merge_moments`, :func:`merge_covariance`,
:func:`tree_merge_moments`, :func:`tree_merge_covariance`) compose directly with
``jax.jit``, ``jax.vmap``, and ``jax.shard_map(..., out_specs=P("data"), check_vma=True)``
using ``ceil(log2(D))`` tree reduction across shards. Stateful :class:`StreamingMoments`
and :class:`StreamingCovariance` modules store running accumulators in
``flax.nnx.MetricState`` variables.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import ArrayLike, DTypeLike
from substrax.math import pow2_divisor, safe_root
from substrax.solver import nan_when_false


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class MomentsState:
    """Weighted central-moment accumulator up to fourth order (Pebay 2016).

    Attributes:
        weight: Total accumulated sample weight ``W = sum w_i``.
        weight_sq: Sum of squared sample weights ``W2 = sum w_i^2``.
        mean: Weighted mean ``mu = (1 / W) sum w_i x_i``.
        m2: Weighted second central sum ``sum w_i (x_i - mu)^2``.
        m3: Weighted third central sum ``sum w_i (x_i - mu)^3``.
        m4: Weighted fourth central sum ``sum w_i (x_i - mu)^4``.
    """

    weight: jax.Array
    weight_sq: jax.Array
    mean: jax.Array
    m2: jax.Array
    m3: jax.Array
    m4: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class CovarianceState:
    """Weighted pairwise covariance accumulator (Pebay 2016, Eq. 3.15).

    Attributes:
        weight: Total accumulated sample weight ``W = sum w_i``.
        weight_sq: Sum of squared sample weights ``W2 = sum w_i^2``.
        mean_x: Weighted mean of ``x``.
        mean_y: Weighted mean of ``y``.
        m2_x: Weighted second central sum of ``x``.
        m2_y: Weighted second central sum of ``y``.
        c_xy: Weighted central co-moment ``sum w_i (x_i - mu_x)(y_i - mu_y)``.
    """

    weight: jax.Array
    weight_sq: jax.Array
    mean_x: jax.Array
    mean_y: jax.Array
    m2_x: jax.Array
    m2_y: jax.Array
    c_xy: jax.Array


def _resolve_state_dtype(dtype: DTypeLike | None, *arrays: jax.Array) -> jnp.dtype:
    """Resolve floating accumulator dtype (at least float32)."""
    if dtype is not None:
        resolved = jnp.dtype(dtype)
        if not jnp.issubdtype(resolved, jnp.floating):
            msg = f"accumulator dtype must be floating, got {resolved}"
            raise TypeError(msg)
        return resolved
    with jax.numpy_dtype_promotion("standard"):
        return jnp.promote_types(jnp.result_type(*arrays, jnp.float32), jnp.float32)


def _zero_moments_state(shape: tuple[int, ...], dtype: jnp.dtype) -> MomentsState:
    """Construct the associative identity element for :class:`MomentsState`."""
    zeros = jnp.zeros(shape, dtype=dtype)
    return MomentsState(
        weight=zeros,
        weight_sq=zeros,
        mean=zeros,
        m2=zeros,
        m3=zeros,
        m4=zeros,
    )


def _zero_covariance_state(shape: tuple[int, ...], dtype: jnp.dtype) -> CovarianceState:
    """Construct the associative identity element for :class:`CovarianceState`."""
    zeros = jnp.zeros(shape, dtype=dtype)
    return CovarianceState(
        weight=zeros,
        weight_sq=zeros,
        mean_x=zeros,
        mean_y=zeros,
        m2_x=zeros,
        m2_y=zeros,
        c_xy=zeros,
    )


def _normalize_batch_weights(
    data_shape: tuple[int, ...],
    *,
    weights: ArrayLike | None,
    mask: ArrayLike | None,
    axis: int,
    dtype: jnp.dtype,
) -> jax.Array:
    """Broadcast ``weights`` and ``mask`` to ``data_shape`` in ``dtype``."""
    zero = jnp.zeros((), dtype=dtype)
    if weights is None:
        w = jnp.ones(data_shape, dtype=dtype)
    else:
        raw_w = jnp.asarray(weights, dtype=dtype)
        if raw_w.ndim == 1 and raw_w.shape[0] == data_shape[axis]:
            expand = tuple(data_shape[i] if i == axis else 1 for i in range(len(data_shape)))
            w = jnp.broadcast_to(raw_w.reshape(expand), data_shape)
        else:
            w = jnp.broadcast_to(raw_w, data_shape)
    if mask is not None:
        raw_m = jnp.asarray(mask, dtype=jnp.bool_)
        if raw_m.ndim == 1 and raw_m.shape[0] == data_shape[axis]:
            expand = tuple(data_shape[i] if i == axis else 1 for i in range(len(data_shape)))
            keep = jnp.broadcast_to(raw_m.reshape(expand), data_shape)
        else:
            keep = jnp.broadcast_to(raw_m, data_shape)
        w = jnp.where(keep, w, zero)
    return w


def moments_from_batch(
    values: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    mask: ArrayLike | None = None,
    axis: int = 0,
    dtype: DTypeLike | None = None,
) -> MomentsState:
    """Compute a :class:`MomentsState` for one batch along ``axis``.

    Masked-out or zero-weighted entries are sanitized before centering so
    non-finite values at excluded positions cannot poison the moments.

    Args:
        values: Sample array with observations along ``axis``.
        weights: Optional non-negative weights (1-D along ``axis`` or broadcastable
            to ``values.shape``).
        mask: Optional boolean mask (1-D along ``axis`` or broadcastable to
            ``values.shape``).
        axis: Observation axis to reduce over (default ``0``).
        dtype: Optional floating accumulator dtype (defaults to at least ``float32``).

    Returns:
        :class:`MomentsState` with ``axis`` reduced out.
    """
    arr = jnp.asarray(values)
    work_dtype = _resolve_state_dtype(dtype, arr)
    x = arr.astype(work_dtype)
    resolved_axis = axis + x.ndim if axis < 0 else axis
    w = _normalize_batch_weights(
        x.shape, weights=weights, mask=mask, axis=resolved_axis, dtype=work_dtype
    )

    zero = jnp.zeros((), dtype=work_dtype)
    one = jnp.ones((), dtype=work_dtype)
    invalid_w = jnp.any(jnp.isnan(w) | (w < zero), axis=resolved_axis)
    active = w > zero
    safe_x = jnp.where(active, x, zero)
    safe_w = jnp.where(active, w, zero)

    w_sum = jnp.sum(safe_w, axis=resolved_axis)
    w_sq_sum = jnp.sum(safe_w * safe_w, axis=resolved_axis)
    has_w = w_sum > zero
    denom = jnp.where(has_w, w_sum, one)

    mean = jnp.where(has_w, jnp.sum(safe_w * safe_x, axis=resolved_axis) / denom, zero)
    mean_exp = jnp.expand_dims(mean, axis=resolved_axis)
    diff = jnp.where(active, safe_x - mean_exp, zero)
    diff2 = diff * diff
    m2 = jnp.sum(safe_w * diff2, axis=resolved_axis)
    m3 = jnp.sum(safe_w * diff2 * diff, axis=resolved_axis)
    m4 = jnp.sum(safe_w * diff2 * diff2, axis=resolved_axis)
    valid = ~invalid_w
    return MomentsState(
        weight=nan_when_false(valid, w_sum),
        weight_sq=nan_when_false(valid, w_sq_sum),
        mean=nan_when_false(valid, mean),
        m2=nan_when_false(valid, m2),
        m3=nan_when_false(valid, m3),
        m4=nan_when_false(valid, m4),
    )


def merge_moments(a: MomentsState, b: MomentsState) -> MomentsState:
    """Associatively merge two :class:`MomentsState` accumulators (Pebay 2016, Eq. 3.6-3.12).

    Handles zero-weight identity states without division by zero so the merge is
    safe under ``jax.debug_nans(True)`` and ``jax.numpy_dtype_promotion("strict")``.

    Args:
        a: First partition moment state.
        b: Second partition moment state with matching shape and dtype.

    Returns:
        Combined :class:`MomentsState` over the union of both partitions.
    """
    dtype = a.mean.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)
    six = jnp.asarray(6.0, dtype=dtype)

    w_a, w_b = a.weight, b.weight
    w = w_a + w_b
    w2 = a.weight_sq + b.weight_sq
    both_pos = (w_a > zero) & (w_b > zero)
    a_empty = w_a <= zero
    safe_w = jnp.where(both_pos, w, one)

    # Zero inactive mean differences before squaring/quartic powers so merging a
    # large-mean state with an empty state never overflows delta^4 * 0 into NaN.
    delta = jnp.where(both_pos, b.mean - a.mean, zero)
    alpha = jnp.where(both_pos, w_b / safe_w, zero)
    beta = jnp.where(both_pos, w_a / safe_w, zero)

    merged_mean = a.mean + alpha * delta
    delta2 = delta * delta
    # w_a * alpha = w_a * w_b / w; avoids forming w_a * w_b product before dividing by w.
    w_ab_over_w = w_a * alpha
    merged_m2 = a.m2 + b.m2 + delta2 * w_ab_over_w
    merged_m3 = (
        a.m3
        + b.m3
        + three * delta * (beta * b.m2 - alpha * a.m2)
        + delta2 * delta * w_ab_over_w * (beta - alpha)
    )
    alpha2 = alpha * alpha
    beta2 = beta * beta
    merged_m4 = (
        a.m4
        + b.m4
        + four * delta * (beta * b.m3 - alpha * a.m3)
        + six * delta2 * (beta2 * b.m2 + alpha2 * a.m2)
        + delta2 * delta2 * w_ab_over_w * (beta2 - alpha * beta + alpha2)
    )

    def _select(va: jax.Array, vb: jax.Array, vm: jax.Array) -> jax.Array:
        return jnp.where(both_pos, vm, jnp.where(a_empty, vb, va))

    return MomentsState(
        weight=w,
        weight_sq=w2,
        mean=_select(a.mean, b.mean, merged_mean),
        m2=_select(a.m2, b.m2, merged_m2),
        m3=_select(a.m3, b.m3, merged_m3),
        m4=_select(a.m4, b.m4, merged_m4),
    )


def tree_merge_moments(states: MomentsState) -> MomentsState:
    """Reduce a stacked :class:`MomentsState` along axis 0 in ``ceil(log2(D))`` tree steps.

    Designed for combining per-shard moment states produced by
    ``jax.shard_map(..., out_specs=P("data"), check_vma=True)`` with logarithmic
    reduction depth and exact associativity.

    Args:
        states: :class:`MomentsState` whose leaves share leading dimension ``D >= 1``.

    Returns:
        Single combined :class:`MomentsState` with the leading axis removed.

    Raises:
        ValueError: If the leading dimension is zero.
    """
    n_shards = states.weight.shape[0]
    if n_shards < 1:
        msg = f"tree_merge_moments requires at least 1 shard along axis 0, got {n_shards}"
        raise ValueError(msg)
    cur = states
    while cur.weight.shape[0] > 1:
        size = cur.weight.shape[0]
        half = size // 2
        left = jax.tree.map(lambda x, h=half: x[:h], cur)
        right = jax.tree.map(lambda x, h=half: x[h : 2 * h], cur)
        merged = jax.vmap(merge_moments)(left, right)
        if size % 2 == 1:
            odd = jax.tree.map(lambda x: x[-1:], cur)
            cur = jax.tree.map(lambda m, o: jnp.concatenate([m, o], axis=0), merged, odd)
        else:
            cur = merged
    return jax.tree.map(lambda x: x[0], cur)


def moments_summary(state: MomentsState, *, ddof: int = 0) -> dict[str, jax.Array]:
    """Derive summary statistics from a :class:`MomentsState`.

    When ``ddof == 1``, uses the reliability-weighted unbiased denominator
    ``W - W2 / W`` (reducing identically to ``N - 1`` for unit weights).

    Args:
        state: Accumulated :class:`MomentsState`.
        ddof: Degrees of freedom (``0`` for population, ``1`` for unbiased reliability-weighted).

    Returns:
        Dictionary with ``"weight"``, ``"effective_sample_size"``, ``"mean"``,
        ``"variance"``, ``"std"``, ``"skewness"``, and ``"excess_kurtosis"``.

    Raises:
        ValueError: If ``ddof`` is not ``0`` or ``1``.
    """
    if ddof not in (0, 1):
        msg = f"ddof must be 0 or 1, got {ddof}"
        raise ValueError(msg)
    dtype = state.mean.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)

    w = state.weight
    w2 = state.weight_sq
    has_w = w > zero
    safe_w = jnp.where(has_w, w, one)
    has_w2 = w2 > zero
    safe_w2 = jnp.where(has_w2, w2, one)
    n_eff = jnp.where(has_w & has_w2, (w * w) / safe_w2, zero)

    mean_out = nan_when_false(has_w, state.mean)
    pop_var = jnp.maximum(state.m2 / safe_w, zero)
    if ddof == 0:
        var_valid = has_w
        var_val = pop_var
    else:
        # Scale by an exact power of two so (w / s)^2 > w2 / s^2 is bit-exact False
        # for every single-sample weight (where w2 == fl(w * w) exactly) without overflow.
        w_scale = pow2_divisor(safe_w)
        w_scaled = safe_w / w_scale
        w2_scaled = w2 / (w_scale * w_scale)
        denom = w - w2 / safe_w
        var_valid = has_w & (w_scaled * w_scaled > w2_scaled) & (denom > zero)
        safe_denom = jnp.where(var_valid, denom, one)
        var_val = jnp.maximum(state.m2 / safe_denom, zero)

    variance_out = nan_when_false(var_valid, var_val)
    std_out = nan_when_false(var_valid, safe_root(var_val))

    pos_var = has_w & (pop_var > zero)
    safe_pop_var = jnp.where(pos_var, pop_var, one)
    safe_pop_std = safe_root(safe_pop_var)
    skew_val = (state.m3 / safe_w) / (safe_pop_var * safe_pop_std)
    kurt_val = (state.m4 / safe_w) / (safe_pop_var * safe_pop_var) - three

    return {
        "weight": w,
        "effective_sample_size": n_eff,
        "mean": mean_out,
        "variance": variance_out,
        "std": std_out,
        "skewness": nan_when_false(pos_var, skew_val),
        "excess_kurtosis": nan_when_false(pos_var, kurt_val),
    }


def covariance_from_batch(
    x: ArrayLike,
    y: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    mask: ArrayLike | None = None,
    axis: int = 0,
    dtype: DTypeLike | None = None,
) -> CovarianceState:
    """Compute a :class:`CovarianceState` for paired batch arrays ``(x, y)`` along ``axis``.

    Args:
        x: First variable array with observations along ``axis``.
        y: Second variable array with the same shape as ``x``.
        weights: Optional non-negative sample weights.
        mask: Optional boolean mask.
        axis: Observation axis to reduce over (default ``0``).
        dtype: Optional floating accumulator dtype (at least ``float32``).

    Returns:
        :class:`CovarianceState` with ``axis`` reduced out.

    Raises:
        ValueError: If ``x`` and ``y`` do not have identical shapes.
    """
    x_raw, y_raw = jnp.asarray(x), jnp.asarray(y)
    if x_raw.shape != y_raw.shape:
        msg = f"x and y must have matching shapes, got {x_raw.shape} vs {y_raw.shape}"
        raise ValueError(msg)
    work_dtype = _resolve_state_dtype(dtype, x_raw, y_raw)
    xf, yf = x_raw.astype(work_dtype), y_raw.astype(work_dtype)
    resolved_axis = axis + xf.ndim if axis < 0 else axis
    w = _normalize_batch_weights(
        xf.shape, weights=weights, mask=mask, axis=resolved_axis, dtype=work_dtype
    )

    zero = jnp.zeros((), dtype=work_dtype)
    one = jnp.ones((), dtype=work_dtype)
    invalid_w = jnp.any(jnp.isnan(w) | (w < zero), axis=resolved_axis)
    active = w > zero
    safe_x = jnp.where(active, xf, zero)
    safe_y = jnp.where(active, yf, zero)
    safe_w = jnp.where(active, w, zero)

    w_sum = jnp.sum(safe_w, axis=resolved_axis)
    w_sq_sum = jnp.sum(safe_w * safe_w, axis=resolved_axis)
    has_w = w_sum > zero
    denom = jnp.where(has_w, w_sum, one)

    mean_x = jnp.where(has_w, jnp.sum(safe_w * safe_x, axis=resolved_axis) / denom, zero)
    mean_y = jnp.where(has_w, jnp.sum(safe_w * safe_y, axis=resolved_axis) / denom, zero)
    dx = jnp.where(active, safe_x - jnp.expand_dims(mean_x, axis=resolved_axis), zero)
    dy = jnp.where(active, safe_y - jnp.expand_dims(mean_y, axis=resolved_axis), zero)
    valid = ~invalid_w
    return CovarianceState(
        weight=nan_when_false(valid, w_sum),
        weight_sq=nan_when_false(valid, w_sq_sum),
        mean_x=nan_when_false(valid, mean_x),
        mean_y=nan_when_false(valid, mean_y),
        m2_x=nan_when_false(valid, jnp.sum(safe_w * dx * dx, axis=resolved_axis)),
        m2_y=nan_when_false(valid, jnp.sum(safe_w * dy * dy, axis=resolved_axis)),
        c_xy=nan_when_false(valid, jnp.sum(safe_w * dx * dy, axis=resolved_axis)),
    )


def merge_covariance(a: CovarianceState, b: CovarianceState) -> CovarianceState:
    """Associatively merge two :class:`CovarianceState` accumulators (Pebay 2016, Eq. 3.15).

    Args:
        a: First partition covariance state.
        b: Second partition covariance state with matching shape and dtype.

    Returns:
        Combined :class:`CovarianceState` over the union of both partitions.
    """
    dtype = a.mean_x.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)

    w_a, w_b = a.weight, b.weight
    w = w_a + w_b
    w2 = a.weight_sq + b.weight_sq
    both_pos = (w_a > zero) & (w_b > zero)
    a_empty = w_a <= zero
    safe_w = jnp.where(both_pos, w, one)

    dx = jnp.where(both_pos, b.mean_x - a.mean_x, zero)
    dy = jnp.where(both_pos, b.mean_y - a.mean_y, zero)
    alpha = jnp.where(both_pos, w_b / safe_w, zero)
    w_ab_over_w = w_a * alpha

    merged_mx = a.mean_x + alpha * dx
    merged_my = a.mean_y + alpha * dy
    merged_m2x = a.m2_x + b.m2_x + dx * dx * w_ab_over_w
    merged_m2y = a.m2_y + b.m2_y + dy * dy * w_ab_over_w
    merged_cxy = a.c_xy + b.c_xy + dx * dy * w_ab_over_w

    def _select(va: jax.Array, vb: jax.Array, vm: jax.Array) -> jax.Array:
        return jnp.where(both_pos, vm, jnp.where(a_empty, vb, va))

    return CovarianceState(
        weight=w,
        weight_sq=w2,
        mean_x=_select(a.mean_x, b.mean_x, merged_mx),
        mean_y=_select(a.mean_y, b.mean_y, merged_my),
        m2_x=_select(a.m2_x, b.m2_x, merged_m2x),
        m2_y=_select(a.m2_y, b.m2_y, merged_m2y),
        c_xy=_select(a.c_xy, b.c_xy, merged_cxy),
    )


def tree_merge_covariance(states: CovarianceState) -> CovarianceState:
    """Reduce a stacked :class:`CovarianceState` along axis 0 in ``ceil(log2(D))`` steps.

    Args:
        states: :class:`CovarianceState` whose leaves share leading dimension ``D >= 1``.

    Returns:
        Single combined :class:`CovarianceState` with the leading axis removed.

    Raises:
        ValueError: If the leading dimension is zero.
    """
    n_shards = states.weight.shape[0]
    if n_shards < 1:
        msg = f"tree_merge_covariance requires at least 1 shard along axis 0, got {n_shards}"
        raise ValueError(msg)
    cur = states
    while cur.weight.shape[0] > 1:
        size = cur.weight.shape[0]
        half = size // 2
        left = jax.tree.map(lambda x, h=half: x[:h], cur)
        right = jax.tree.map(lambda x, h=half: x[h : 2 * h], cur)
        merged = jax.vmap(merge_covariance)(left, right)
        if size % 2 == 1:
            odd = jax.tree.map(lambda x: x[-1:], cur)
            cur = jax.tree.map(lambda m, o: jnp.concatenate([m, o], axis=0), merged, odd)
        else:
            cur = merged
    return jax.tree.map(lambda x: x[0], cur)


def covariance_summary(state: CovarianceState, *, ddof: int = 0) -> dict[str, jax.Array]:
    """Derive covariance, variances, and Pearson correlation from a :class:`CovarianceState`.

    Args:
        state: Accumulated :class:`CovarianceState`.
        ddof: Degrees of freedom (``0`` for population, ``1`` for unbiased reliability-weighted).

    Returns:
        Dictionary with ``"weight"``, ``"effective_sample_size"``, ``"mean_x"``,
        ``"mean_y"``, ``"variance_x"``, ``"variance_y"``, ``"covariance"``, and
        ``"correlation"``.

    Raises:
        ValueError: If ``ddof`` is not ``0`` or ``1``.
    """
    if ddof not in (0, 1):
        msg = f"ddof must be 0 or 1, got {ddof}"
        raise ValueError(msg)
    dtype = state.mean_x.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)

    w = state.weight
    w2 = state.weight_sq
    has_w = w > zero
    safe_w = jnp.where(has_w, w, one)
    has_w2 = w2 > zero
    safe_w2 = jnp.where(has_w2, w2, one)
    n_eff = jnp.where(has_w & has_w2, (w * w) / safe_w2, zero)

    if ddof == 0:
        valid = has_w
        denom = safe_w
    else:
        w_scale = pow2_divisor(safe_w)
        w_scaled = safe_w / w_scale
        w2_scaled = w2 / (w_scale * w_scale)
        raw_denom = w - w2 / safe_w
        valid = has_w & (w_scaled * w_scaled > w2_scaled) & (raw_denom > zero)
        denom = jnp.where(valid, raw_denom, one)

    var_x = jnp.maximum(state.m2_x / denom, zero)
    var_y = jnp.maximum(state.m2_y / denom, zero)
    cov_xy = state.c_xy / denom

    pos_prod = has_w & (state.m2_x > zero) & (state.m2_y > zero)
    safe_m2x = jnp.where(pos_prod, state.m2_x, one)
    safe_m2y = jnp.where(pos_prod, state.m2_y, one)
    corr = jnp.clip(state.c_xy / safe_root(safe_m2x * safe_m2y), -one, one)

    return {
        "weight": w,
        "effective_sample_size": n_eff,
        "mean_x": nan_when_false(has_w, state.mean_x),
        "mean_y": nan_when_false(has_w, state.mean_y),
        "variance_x": nan_when_false(valid, var_x),
        "variance_y": nan_when_false(valid, var_y),
        "covariance": nan_when_false(valid, cov_xy),
        "correlation": nan_when_false(pos_prod, corr),
    }


class StreamingMoments(nnx.Module):
    """Stateful ``nnx.Module`` accumulating weighted moments (M1-M4, W2) in ``nnx.MetricState``.

    Unlike ``flax.nnx.metrics.Welford``, supports arbitrary feature shapes, explicit
    non-negative sample weights and boolean masks, higher-order moments (skewness,
    excess kurtosis), unbiased reliability-weighted ``ddof=1`` variance, exact
    associative merging across distributed shards, and ``float64`` accumulation under
    ``with jax.enable_x64(True):``.
    """

    def __init__(  # noqa: DOC502  # _resolve_state_dtype raises TypeError
        self,
        shape: tuple[int, ...] = (),
        *,
        dtype: DTypeLike = jnp.float32,
    ) -> None:
        """Initialize zero-weight moment accumulators.

        Args:
            shape: Non-reduced feature shape (``()`` for scalar statistics).
            dtype: Floating accumulator dtype (default ``jnp.float32``).

        Raises:
            TypeError: If ``dtype`` is not a floating dtype.
        """
        resolved = _resolve_state_dtype(dtype)
        self._shape = tuple(shape)
        self._dtype = resolved
        init = _zero_moments_state(self._shape, self._dtype)
        self.weight = nnx.metrics.MetricState(init.weight)
        self.weight_sq = nnx.metrics.MetricState(init.weight_sq)
        self.mean = nnx.metrics.MetricState(init.mean)
        self.m2 = nnx.metrics.MetricState(init.m2)
        self.m3 = nnx.metrics.MetricState(init.m3)
        self.m4 = nnx.metrics.MetricState(init.m4)

    @property
    def state(self) -> MomentsState:
        """Return the current immutable :class:`MomentsState` snapshot."""
        return MomentsState(
            weight=self.weight[...],
            weight_sq=self.weight_sq[...],
            mean=self.mean[...],
            m2=self.m2[...],
            m3=self.m3[...],
            m4=self.m4[...],
        )

    def _assign(self, next_state: MomentsState) -> None:
        self.weight[...] = next_state.weight
        self.weight_sq[...] = next_state.weight_sq
        self.mean[...] = next_state.mean
        self.m2[...] = next_state.m2
        self.m3[...] = next_state.m3
        self.m4[...] = next_state.m4

    def merge_state(self, other: MomentsState) -> None:
        """Merge an external :class:`MomentsState` into this accumulator in-place.

        Args:
            other: Partition state with matching shape and dtype.
        """
        self._assign(merge_moments(self.state, other))

    def update(
        self,
        values: ArrayLike,
        *,
        weights: ArrayLike | None = None,
        mask: ArrayLike | None = None,
        axis: int = 0,
    ) -> None:
        """Fold one batch of observations into the running moments.

        Args:
            values: Observation array whose non-``axis`` shape matches ``shape``.
            weights: Optional non-negative sample weights.
            mask: Optional boolean inclusion mask.
            axis: Observation axis to reduce over (default ``0``).
        """
        batch_state = moments_from_batch(
            values, weights=weights, mask=mask, axis=axis, dtype=self._dtype
        )
        self.merge_state(batch_state)

    def compute(self, *, ddof: int = 0) -> dict[str, jax.Array]:
        """Compute summary statistics from the accumulated state.

        Args:
            ddof: Degrees of freedom (``0`` population or ``1`` reliability-weighted unbiased).

        Returns:
            Dictionary with ``"weight"``, ``"effective_sample_size"``, ``"mean"``,
            ``"variance"``, ``"std"``, ``"skewness"``, and ``"excess_kurtosis"``.
        """
        return moments_summary(self.state, ddof=ddof)

    def reset(self) -> None:
        """Reset all metric state variables to the zero-weight identity."""
        self._assign(_zero_moments_state(self._shape, self._dtype))


class StreamingCovariance(nnx.Module):
    """Stateful ``nnx.Module`` accumulating weighted covariance and correlation."""

    def __init__(  # noqa: DOC502  # _resolve_state_dtype raises TypeError
        self,
        shape: tuple[int, ...] = (),
        *,
        dtype: DTypeLike = jnp.float32,
    ) -> None:
        """Initialize zero-weight covariance accumulators.

        Args:
            shape: Non-reduced feature shape (``()`` for scalar covariance).
            dtype: Floating accumulator dtype (default ``jnp.float32``).

        Raises:
            TypeError: If ``dtype`` is not a floating dtype.
        """
        resolved = _resolve_state_dtype(dtype)
        self._shape = tuple(shape)
        self._dtype = resolved
        init = _zero_covariance_state(self._shape, self._dtype)
        self.weight = nnx.metrics.MetricState(init.weight)
        self.weight_sq = nnx.metrics.MetricState(init.weight_sq)
        self.mean_x = nnx.metrics.MetricState(init.mean_x)
        self.mean_y = nnx.metrics.MetricState(init.mean_y)
        self.m2_x = nnx.metrics.MetricState(init.m2_x)
        self.m2_y = nnx.metrics.MetricState(init.m2_y)
        self.c_xy = nnx.metrics.MetricState(init.c_xy)

    @property
    def state(self) -> CovarianceState:
        """Return the current immutable :class:`CovarianceState` snapshot."""
        return CovarianceState(
            weight=self.weight[...],
            weight_sq=self.weight_sq[...],
            mean_x=self.mean_x[...],
            mean_y=self.mean_y[...],
            m2_x=self.m2_x[...],
            m2_y=self.m2_y[...],
            c_xy=self.c_xy[...],
        )

    def _assign(self, next_state: CovarianceState) -> None:
        self.weight[...] = next_state.weight
        self.weight_sq[...] = next_state.weight_sq
        self.mean_x[...] = next_state.mean_x
        self.mean_y[...] = next_state.mean_y
        self.m2_x[...] = next_state.m2_x
        self.m2_y[...] = next_state.m2_y
        self.c_xy[...] = next_state.c_xy

    def merge_state(self, other: CovarianceState) -> None:
        """Merge an external :class:`CovarianceState` into this accumulator in-place.

        Args:
            other: Partition state with matching shape and dtype.
        """
        self._assign(merge_covariance(self.state, other))

    def update(
        self,
        x: ArrayLike,
        y: ArrayLike,
        *,
        weights: ArrayLike | None = None,
        mask: ArrayLike | None = None,
        axis: int = 0,
    ) -> None:
        """Fold one batch of paired ``(x, y)`` observations into the running state.

        Args:
            x: First variable array.
            y: Second variable array matching ``x.shape``.
            weights: Optional non-negative sample weights.
            mask: Optional boolean inclusion mask.
            axis: Observation axis to reduce over (default ``0``).
        """
        batch_state = covariance_from_batch(
            x, y, weights=weights, mask=mask, axis=axis, dtype=self._dtype
        )
        self.merge_state(batch_state)

    def compute(self, *, ddof: int = 0) -> dict[str, jax.Array]:
        """Compute covariance, variances, and Pearson correlation from accumulated state.

        Args:
            ddof: Degrees of freedom (``0`` population or ``1`` reliability-weighted unbiased).

        Returns:
            Dictionary with ``"weight"``, ``"effective_sample_size"``, ``"mean_x"``,
            ``"mean_y"``, ``"variance_x"``, ``"variance_y"``, ``"covariance"``, and
            ``"correlation"``.
        """
        return covariance_summary(self.state, ddof=ddof)

    def reset(self) -> None:
        """Reset all metric state variables to the zero-weight identity."""
        self._assign(_zero_covariance_state(self._shape, self._dtype))
