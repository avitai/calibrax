"""Core probability-vector divergences (KL, reverse KL, JS) and 1D Wasserstein-p distance."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import rel_entr as _rel_entr
from jax.typing import ArrayLike
from substrax.math import pow2_divisor, safe_root, working_float_dtype

from calibrax.metrics._utils import reduce_values
from calibrax.metrics.functional._pairwise import safe_abs_power


def _validate_positive_eps(eps: float | None) -> None:
    """Validate optional probability clipping floor."""
    if eps is not None and (not math.isfinite(eps) or eps <= 0.0):
        msg = f"eps must be finite and positive, got {eps!r}"
        raise ValueError(msg)


def _clip_and_renormalize(
    arr: jax.Array,
    eps: float,
    *,
    sum_axis: int | tuple[int, ...] | None,
) -> jax.Array:
    """Clip probabilities to ``[eps, 1]`` and renormalize along the distribution axis."""
    dtype = arr.dtype
    clipped = jnp.clip(arr, jnp.asarray(eps, dtype=dtype), jnp.ones((), dtype=dtype))
    return clipped / jnp.sum(clipped, axis=sum_axis, keepdims=True)


def _distribution_sum_axis(
    *,
    axis: int | tuple[int, ...] | None,
    reduction: str | None,
    weights: ArrayLike | None,
) -> int | tuple[int, ...] | None:
    """Resolve the axis over which a probability distribution sums to one."""
    if axis is None and reduction is None and weights is None:
        return None
    return -1 if axis is None else axis


def _kl_elementwise(
    p: ArrayLike,
    q: ArrayLike,
    *,
    log_p: ArrayLike | None = None,
    log_q: ArrayLike | None = None,
    eps: float | None = None,
    sum_axis: int | tuple[int, ...] | None = None,
) -> jax.Array:
    """Compute elementwise ``p * log(p / q)`` via ``jax.scipy.special.rel_entr`` or log inputs."""
    _validate_positive_eps(eps)
    p_raw = jnp.asarray(p)
    q_raw = jnp.asarray(q)
    dtype_inputs: list[ArrayLike] = [p_raw, q_raw]
    if log_p is not None:
        dtype_inputs.append(jnp.asarray(log_p))
    if log_q is not None:
        dtype_inputs.append(jnp.asarray(log_q))
    dtype = working_float_dtype(*dtype_inputs)
    p_arr = p_raw.astype(dtype)
    q_arr = q_raw.astype(dtype)
    if log_p is None and log_q is None:
        if eps is not None:
            p_arr = _clip_and_renormalize(p_arr, eps, sum_axis=sum_axis)
            q_arr = _clip_and_renormalize(q_arr, eps, sum_axis=sum_axis)
        return _rel_entr(p_arr, q_arr)
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    pos_inf = jnp.asarray(jnp.inf, dtype=dtype)
    if eps is not None:
        if log_p is None:
            p_arr = _clip_and_renormalize(p_arr, eps, sum_axis=sum_axis)
        if log_q is None:
            q_arr = _clip_and_renormalize(q_arr, eps, sum_axis=sum_axis)
    pos_p = p_arr > zero
    if log_p is None:
        lp = jnp.log(jnp.where(pos_p, p_arr, one))
    else:
        lp = jnp.where(pos_p, jnp.asarray(log_p, dtype=dtype), zero)
    if log_q is None:
        valid_q_domain = q_arr >= zero
        lq = jnp.log(jnp.where(pos_p & valid_q_domain, q_arr, one))
        valid_domain = (p_arr >= zero) & valid_q_domain
    else:
        lq = jnp.where(pos_p, jnp.asarray(log_q, dtype=dtype), zero)
        valid_domain = p_arr >= zero
    terms = jnp.where(pos_p, p_arr * (lp - lq), zero)
    return jnp.where(valid_domain, terms, pos_inf)


def _reduce_divergence_terms(
    terms: jax.Array,
    *,
    axis: int | tuple[int, ...] | None,
    reduction: str | None,
    weights: ArrayLike | None,
) -> jax.Array:
    """Sum elementwise divergence terms and apply optional batch reduction."""
    if axis is None and reduction is None and weights is None:
        return jnp.sum(terms)
    sum_axis = -1 if axis is None else axis
    per_dist = jnp.sum(terms, axis=sum_axis)
    return reduce_values(
        per_dist,
        weights=weights,
        reduction="mean" if reduction is None else reduction,
    )


def kl_divergence(  # noqa: DOC502  # ValueError raised via _kl_elementwise / reduce_values
    p: ArrayLike,
    q: ArrayLike,
    *,
    log_p: ArrayLike | None = None,
    log_q: ArrayLike | None = None,
    eps: float | None = None,
    axis: int | tuple[int, ...] | None = None,
    reduction: str | None = None,
    weights: ArrayLike | None = None,
) -> jax.Array:
    """Kullback-Leibler divergence: ``sum(p * log(p / q))``.

    Delegates elementwise terms to ``jax.scipy.special.rel_entr`` when log probabilities
    are not pre-supplied, yielding exact ``0 * log(0 / q) = 0``, ``p * log(p / 0) = +inf``,
    and ``+inf`` for negative probabilities across both probability and log-input paths,
    with finite gradients under ``strict`` dtype promotion and ``jax.debug_nans(True)``.
    When ``eps`` is provided, clipped probability arrays are renormalized along the
    distribution axis so the result remains in ``[0, inf)``.

    Note:
        Direction: LOWER (0.0 = identical distributions).
        Range: [0, inf).
        Not symmetric, not a true metric.

    Args:
        p: True distribution (probability vector or batch of distributions).
        q: Approximate distribution (probability vector or batch of distributions).
        log_p: Optional pre-computed ``log(p)``.
        log_q: Optional pre-computed ``log(q)``.
        eps: Optional positive clipping floor for probabilities (renormalized after clipping).
        axis: Optional axis or axes defining the distribution dimension(s) to sum over.
        reduction: Optional reduction across remaining axes (``"none"``, ``"mean"``,
            ``"sum"``, ``"batch_sum"``).
        weights: Optional weights for ``reduction``.

    Returns:
        KL divergence as a scalar (or reduced array when ``reduction="none"``).

    Raises:
        ValueError: If ``eps`` is non-positive or ``reduction`` is invalid.
    """
    sum_axis = _distribution_sum_axis(axis=axis, reduction=reduction, weights=weights)
    terms = _kl_elementwise(p, q, log_p=log_p, log_q=log_q, eps=eps, sum_axis=sum_axis)
    return _reduce_divergence_terms(terms, axis=axis, reduction=reduction, weights=weights)


def reverse_kl_divergence(
    p: ArrayLike,
    q: ArrayLike,
    *,
    log_p: ArrayLike | None = None,
    log_q: ArrayLike | None = None,
    eps: float | None = None,
    axis: int | tuple[int, ...] | None = None,
    reduction: str | None = None,
    weights: ArrayLike | None = None,
) -> jax.Array:
    """Reverse KL divergence: ``KL(q || p)``.

    Note:
        Direction: LOWER (0.0 = identical distributions).
        Range: [0, inf).
        Not symmetric. ``reverse_kl(p, q) = kl(q, p)``.

    Args:
        p: First distribution.
        q: Second distribution.
        log_p: Optional pre-computed ``log(p)``.
        log_q: Optional pre-computed ``log(q)``.
        eps: Optional positive clipping floor for probabilities (renormalized after clipping).
        axis: Optional distribution axis or axes to sum over.
        reduction: Optional batch reduction (``"none"``, ``"mean"``, ``"sum"``, ``"batch_sum"``).
        weights: Optional weights for ``reduction``.

    Returns:
        Reverse KL divergence as a scalar (or reduced array when ``reduction="none"``).
    """
    return kl_divergence(
        q,
        p,
        log_p=log_q,
        log_q=log_p,
        eps=eps,
        axis=axis,
        reduction=reduction,
        weights=weights,
    )


def js_divergence(  # noqa: DOC502  # ValueError raised via _validate_positive_eps / reduce_values
    p: ArrayLike,
    q: ArrayLike,
    *,
    eps: float | None = None,
    axis: int | tuple[int, ...] | None = None,
    reduction: str | None = None,
    weights: ArrayLike | None = None,
) -> jax.Array:
    """Jensen-Shannon divergence ``0.5 * KL(p || m) + 0.5 * KL(q || m)`` with ``m = 0.5 * (p + q)``.

    Note:
        Direction: LOWER (0.0 = identical distributions).
        Range: [0, ln(2)] with natural log.
        Symmetric. Not itself a metric (its square root is a true metric).

    Args:
        p: First probability vector or batch of distributions.
        q: Second probability vector or batch of distributions.
        eps: Optional positive clipping floor for probabilities (renormalized after clipping).
        axis: Optional distribution axis or axes to sum over.
        reduction: Optional batch reduction (``"none"``, ``"mean"``, ``"sum"``, ``"batch_sum"``).
        weights: Optional weights for ``reduction``.

    Returns:
        JS divergence as a scalar (or reduced array when ``reduction="none"``).

    Raises:
        ValueError: If ``eps`` is non-positive or ``reduction`` is invalid.
    """
    _validate_positive_eps(eps)
    p_raw = jnp.asarray(p)
    q_raw = jnp.asarray(q)
    dtype = working_float_dtype(p_raw, q_raw)
    p_arr = p_raw.astype(dtype)
    q_arr = q_raw.astype(dtype)
    if eps is not None:
        sum_axis = _distribution_sum_axis(axis=axis, reduction=reduction, weights=weights)
        p_arr = _clip_and_renormalize(p_arr, eps, sum_axis=sum_axis)
        q_arr = _clip_and_renormalize(q_arr, eps, sum_axis=sum_axis)
    half = jnp.asarray(0.5, dtype=dtype)
    m = half * (p_arr + q_arr)
    terms = half * (_rel_entr(p_arr, m) + _rel_entr(q_arr, m))
    return _reduce_divergence_terms(terms, axis=axis, reduction=reduction, weights=weights)


def _unequal_quantile_diffs_and_weights(
    p_sorted: jax.Array,
    q_sorted: jax.Array,
    *,
    sort_axis: int,
) -> tuple[jax.Array, jax.Array]:
    """Build exact empirical quantile differences and interval weights for unequal sizes."""
    n = p_sorted.shape[sort_axis]
    m = q_sorted.shape[sort_axis]
    g = math.gcd(n, m)
    n_r = n // g
    m_r = m // g
    total = n_r * m_r
    grid = np.sort(
        np.concatenate(
            (
                np.array([0], dtype=np.int64),
                np.arange(1, n, dtype=np.int64) * m_r,
                np.arange(1, m, dtype=np.int64) * n_r,
                np.array([total], dtype=np.int64),
            )
        )
    )
    du = grid[1:] - grid[:-1]
    keep = du > 0
    left = grid[:-1][keep]
    idx_p = jnp.asarray(np.minimum(left // m_r, n - 1), dtype=jnp.int32)
    idx_q = jnp.asarray(np.minimum(left // n_r, m - 1), dtype=jnp.int32)
    w_1d = jnp.asarray(du[keep] / float(total), dtype=p_sorted.dtype)
    norm_axis = sort_axis % p_sorted.ndim
    w_shape = [1] * p_sorted.ndim
    w_shape[norm_axis] = w_1d.shape[0]
    p_q = jnp.take(p_sorted, idx_p, axis=sort_axis)
    q_q = jnp.take(q_sorted, idx_q, axis=sort_axis)
    return p_q - q_q, w_1d.reshape(w_shape)


def wasserstein_1d(  # noqa: DOC502  # ValueError raised via reduce_values
    p: ArrayLike,
    q: ArrayLike,
    *,
    order: float = 1.0,
    axis: int | None = None,
    reduction: str | None = None,
    weights: ArrayLike | None = None,
) -> jax.Array:
    """1D Wasserstein-p (Earth Mover's) distance between empirical sample sets.

    Evaluates the exact 1D quantile integral
    ``(integral_0^1 |F_p^{-1}(u) - F_q^{-1}(u)|^order du)^(1 / order)`` for both equal and
    unequal sample sizes, with radix-2 rescaling across all orders (including ``order=1``)
    so extreme scales avoid overflow/underflow and identical samples have finite zero
    gradients.

    Note:
        Direction: LOWER (0.0 = identical distributions).
        Range: [0, inf).
        True metric. Symmetric.

    Args:
        p: First sample array.
        q: Second sample array (may have a different sample count along the sort axis;
            non-sample batch dimensions must match).
        order: Wasserstein order ``>= 1.0`` (default ``1.0``; ``2.0`` gives W2).
        axis: Optional axis along which to sort and compute per-slice distance.
        reduction: Optional reduction across remaining axes (``"none"``, ``"mean"``,
            ``"sum"``, ``"batch_sum"``).
        weights: Optional weights for ``reduction``.

    Returns:
        Wasserstein-p distance as a scalar (or reduced array when ``reduction="none"``).

    Raises:
        ValueError: If ``order < 1.0``, either input is empty, non-sort dimensions mismatch,
            or ``reduction`` is invalid.
    """
    if isinstance(order, bool) or not (math.isfinite(order) and order >= 1.0):
        msg = f"wasserstein_1d requires finite order >= 1.0, got {order!r}"
        raise ValueError(msg)
    p_raw = jnp.asarray(p)
    q_raw = jnp.asarray(q)
    dtype = working_float_dtype(p_raw, q_raw)
    p_arr = p_raw.astype(dtype)
    q_arr = q_raw.astype(dtype)
    flat_mode = axis is None and reduction is None and weights is None
    if flat_mode:
        p_sorted = jnp.sort(p_arr.ravel())
        q_sorted = jnp.sort(q_arr.ravel())
        sort_axis = 0
    else:
        if p_arr.ndim != q_arr.ndim:
            msg = f"wasserstein_1d rank mismatch: {p_arr.shape} vs {q_arr.shape}"
            raise ValueError(msg)
        sort_axis = (-1 if axis is None else axis) % p_arr.ndim
        p_batch = p_arr.shape[:sort_axis] + p_arr.shape[sort_axis + 1 :]
        q_batch = q_arr.shape[:sort_axis] + q_arr.shape[sort_axis + 1 :]
        if p_batch != q_batch:
            msg = f"wasserstein_1d non-sample shape mismatch: {p_arr.shape} vs {q_arr.shape}"
            raise ValueError(msg)
        p_sorted = jnp.sort(p_arr, axis=sort_axis)
        q_sorted = jnp.sort(q_arr, axis=sort_axis)

    if p_sorted.shape[sort_axis] == 0 or q_sorted.shape[sort_axis] == 0:
        msg = "wasserstein_1d requires at least one sample in p and q"
        raise ValueError(msg)

    if p_sorted.shape[sort_axis] == q_sorted.shape[sort_axis]:
        diff = p_sorted - q_sorted
        interval_w: jax.Array | None = None
    else:
        diff, interval_w = _unequal_quantile_diffs_and_weights(
            p_sorted, q_sorted, sort_axis=sort_axis
        )

    scale = pow2_divisor(jnp.max(jnp.abs(diff), axis=sort_axis, keepdims=True))
    u = diff / scale
    scale_out = jnp.squeeze(scale, axis=sort_axis)
    powered = safe_abs_power(u, order)
    mean_pow = (
        jnp.mean(powered, axis=sort_axis)
        if interval_w is None
        else jnp.sum(interval_w * powered, axis=sort_axis)
    )
    if order == 1.0:
        dist = scale_out * mean_pow
    elif order == 2.0:  # noqa: PLR2004
        dist = scale_out * safe_root(mean_pow)
    else:
        dist = scale_out * safe_root(mean_pow, order=order)
    if flat_mode:
        return dist
    return reduce_values(
        dist, weights=weights, reduction="mean" if reduction is None else reduction
    )


__all__ = [
    "js_divergence",
    "kl_divergence",
    "reverse_kl_divergence",
    "wasserstein_1d",
]
