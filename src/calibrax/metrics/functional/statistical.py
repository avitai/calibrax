"""Statistical correlation and agreement metrics.

Pure functions for measuring statistical relationships between
variables. Covers linear correlation, rank correlation, and
agreement measures.

Includes 7 functions: pearson_correlation, spearman_rank_correlation,
kendall_tau, concordance_correlation, correlation_preservation, autocorrelation,
skewness.

``r_squared_adjusted`` is not here. It is a goodness-of-fit measure with a
degrees-of-freedom penalty rather than a correlation or an agreement measure, and it shares
its implementation with ``r_squared``, so both live in
:mod:`calibrax.metrics.functional.regression`.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.scipy.stats import rankdata
from jax.typing import ArrayLike
from substrax.math import as_bool_mask, pow2_divisor, working_float_dtype
from substrax.solver import nan_when_false
from substrax.validation import validate_positive_int

from calibrax.metrics._utils import (
    _FEATURE_MATRIX_NDIM,
    _MIN_CORRELATED_FEATURES,
    _normalize_weights,
    _promote_working_float,
    _scaled_centered,
    _SERIES_NDIM,
    nan_when_empty,
    safe_root,
    sample_weights,
    substitute_excluded,
)
from calibrax.statistics.ranks import midranks


def _flatten_working_pair(a_raw: jax.Array, b_raw: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Flatten two arrays and cast both to their shared ``working_float_dtype``."""
    out_dtype = working_float_dtype(a_raw.dtype, b_raw.dtype)
    a_flat = a_raw.ravel()
    b_flat = b_raw.ravel()
    a_arr = a_flat if a_flat.dtype == out_dtype else a_flat.astype(out_dtype)
    b_arr = b_flat if b_flat.dtype == out_dtype else b_flat.astype(out_dtype)
    return a_arr, b_arr


@jax.jit(inline=True)
def _unweighted_pearson(a_raw: jax.Array, b_raw: jax.Array) -> jax.Array:
    """Compiled unweighted Pearson r preserving power-of-two two-pass centring."""
    a_arr, b_arr = _flatten_working_pair(a_raw, b_raw)
    out_dtype = a_arr.dtype
    a_centered, _, _, a_const = _scaled_centered(a_arr)
    b_centered, _, _, b_const = _scaled_centered(b_arr)
    ss_a = jnp.sum(jnp.square(a_centered))
    ss_b = jnp.sum(jnp.square(b_centered))
    cov = jnp.sum(a_centered * b_centered)
    zero = out_dtype.type(0.0)
    one = out_dtype.type(1.0)
    valid = (~a_const.reshape(())) & (~b_const.reshape(())) & (ss_a > zero) & (ss_b > zero)
    safe_denom = jnp.where(valid, safe_root(ss_a) * safe_root(ss_b), one)
    return nan_when_false(valid, cov / safe_denom)


def pearson_correlation(
    a: ArrayLike,
    b: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> jax.Array:
    """Pearson correlation coefficient.

    Linear correlation: ``cov(a,b) / (std(a) * std(b))``.

    With ``weights`` the means, the covariance and both standard deviations are all
    weighted, which is the standard weighted correlation. Checked against
    ``numpy.cov(aweights=...)``.

    No ``reduction`` or ``axis``, unlike the error metrics in this package: a correlation
    is a ratio of reductions over the whole sample, so there is no per-element value for
    ``reduction="none"`` to return.

    Note:
        Direction: HIGHER (1.0 = perfect positive correlation).
        Range: [-1, 1]. Returns ``NaN`` with exact zero gradient when either
        input is constant (or the selection is empty), matching
        ``scipy.stats.pearsonr`` and differing deliberately from defaults that
        return ``0.0``.
        Measures linear association only.

    Args:
        a: First variable.
        b: Second variable.
        mask: Elements to keep (boolean, broadcastable), or ``None`` for all.
        weights: Element weights (broadcastable), or ``None`` for unit weights.

    Returns:
        Pearson r as a scalar value; ``NaN`` for a selection with no members.

    Raises:
        ValueError: If ``a`` and ``b`` have different element counts.

    Examples:
        >>> import jax.numpy as jnp
        >>> pearson_correlation(jnp.array([1.0, 2.0, 3.0]),
        ...                     jnp.array([1.0, 2.0, 3.0]))
        1.0
    """
    a_raw = jnp.asarray(a)
    b_raw = jnp.asarray(b)
    if a_raw.size != b_raw.size:
        raise ValueError(f"Shape mismatch: a has {a_raw.size} elements, b has {b_raw.size}")
    if mask is None and weights is None:
        if a_raw.size == 0:
            return jnp.array(jnp.nan, dtype=working_float_dtype(a_raw.dtype, b_raw.dtype))
        return _unweighted_pearson(a_raw, b_raw)

    a_arr, b_arr = _flatten_working_pair(a_raw, b_raw)
    out_dtype = a_arr.dtype
    # Fold the mask and weights at the input's own shape, then flatten alongside the data.
    # Broadcasting against the raveled shape instead would refuse a mask shaped like a
    # multi-dimensional input, which is the shape a caller naturally has.
    w = sample_weights(mask, weights, a_raw.shape, dtype=out_dtype).ravel()
    flat_mask = None if mask is None else jnp.broadcast_to(as_bool_mask(mask), a_raw.shape).ravel()
    # Before any arithmetic, so an excluded NaN reaches neither the moments nor the
    # gradient. The unweighted path returned above, so this always has work to do.
    given = None if weights is None else w
    a_arr = substitute_excluded(a_arr, flat_mask, given)
    b_arr = substitute_excluded(b_arr, flat_mask, given)
    return _weighted_pearson(a_arr, b_arr, w)


@jax.jit(inline=True)
def _weighted_pearson(a: jax.Array, b: jax.Array, w: jax.Array) -> jax.Array:
    """The weighted Pearson r of two flat series whose excluded elements are already replaced.

    Args:
        a: First series, flat.
        b: Second series, flat.
        w: Folded weights, flat.

    Returns:
        Pearson r; ``NaN`` for a selection with no weight.
    """
    out_dtype = working_float_dtype(a.dtype, b.dtype, w.dtype)
    a_f = a if a.dtype == out_dtype else a.astype(out_dtype)
    b_f = b if b.dtype == out_dtype else b.astype(out_dtype)
    w_f = w if w.dtype == out_dtype else w.astype(out_dtype)
    w_s, w_sum, has_weight = _normalize_weights(w_f)
    a_centered, _, _, a_const = _scaled_centered(
        a_f, weights=w_s, weight_sum=w_sum, has_weight=has_weight
    )
    b_centered, _, _, b_const = _scaled_centered(
        b_f, weights=w_s, weight_sum=w_sum, has_weight=has_weight
    )
    cov = jnp.sum(w_s * a_centered * b_centered)
    ss_a = jnp.sum(w_s * jnp.square(a_centered))
    ss_b = jnp.sum(w_s * jnp.square(b_centered))
    zero = out_dtype.type(0.0)
    one = out_dtype.type(1.0)
    valid = (
        has_weight & (~a_const.reshape(())) & (~b_const.reshape(())) & (ss_a > zero) & (ss_b > zero)
    )
    safe_denom = jnp.where(valid, safe_root(ss_a) * safe_root(ss_b), one)
    return nan_when_false(valid, cov / safe_denom)


def spearman_rank_correlation(
    a: ArrayLike,
    b: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> jax.Array:
    """Spearman's rank correlation coefficient.

    Pearson correlation computed on ranks, which tied values share as their average
    (``jax.scipy.stats.rankdata``), so the coefficient does not depend on the order the pairs
    are given in.

    **Weights are frequency weights.** A weight ``w_i`` counts element ``i`` as observed
    ``w_i`` times, so for integer weights the coefficient is Spearman's of the sample with
    each element repeated that many times -- what SPSS computes for weighted cases (R's
    ``expss`` reproduces it by repeating rows) and what SAS's ``FREQ`` statement means.
    Integer weights equal that replication to within float32 of
    ``scipy.stats.spearmanr``. The ranks are R Hmisc's ``wtd.rank``, the weight below a value
    plus the midpoint of the weight tied with it, and the coefficient is their weighted
    Pearson r, which is how Spearman's coefficient of a contingency table is computed from
    its counts. ``wtd.rank`` takes any non-negative weights, so a weight need not be an
    integer: the ranks are the same function of the weights.

    Sampling or probability weights are a different question, with no accepted answer: R's
    ``wCorr`` uses its own convention, which does not reproduce replication, and Stata and
    SAS's ``WEIGHT`` statement offer none. Those are not what these weights mean.

    A mask is a 0/1 weight: masked, the coefficient is the retained subset's.

    Note:
        Direction: HIGHER (1.0 = perfect monotonic relationship).
        Range: [-1, 1].

    Args:
        a: First variable.
        b: Second variable.
        mask: Elements to keep (boolean, broadcastable), or ``None`` for all. Ranks are
            computed within the retained subset.
        weights: Frequency weights (non-negative, broadcastable), or ``None`` for one each.

    Returns:
        Spearman rho as a scalar value; ``NaN`` for a selection with no members.

    Raises:
        ValueError: If ``a`` and ``b`` have different element counts.

    Examples:
        >>> import jax.numpy as jnp
        >>> spearman_rank_correlation(jnp.array([1.0, 2.0, 3.0]),
        ...                          jnp.array([1.0, 2.0, 3.0]))
        1.0
    """
    a_raw = jnp.asarray(a)
    a_arr = a_raw.ravel()
    b_arr = jnp.asarray(b).ravel()
    if a_arr.size != b_arr.size:
        raise ValueError(f"Shape mismatch: a has {a_arr.size} elements, b has {b_arr.size}")
    if mask is None and weights is None:
        if a_arr.size == 0:
            return jnp.array(jnp.nan, dtype=working_float_dtype(a_arr.dtype, b_arr.dtype))
        return pearson_correlation(rankdata(a_arr), rankdata(b_arr))
    # Fold at the input's shape and flatten alongside the data, as the other statistics do.
    w = sample_weights(mask, weights, a_raw.shape).ravel()
    flat_mask = None if mask is None else jnp.broadcast_to(as_bool_mask(mask), a_raw.shape).ravel()
    # An excluded element is replaced before ranking, so a NaN there reaches no rank. Its
    # weight is zero, so it adds nothing to any group and no rank moves.
    given = None if weights is None else w
    a_arr = substitute_excluded(a_arr, flat_mask, given)
    b_arr = substitute_excluded(b_arr, flat_mask, given)
    w_s, _, _ = _normalize_weights(w)
    return _weighted_pearson(midranks(a_arr, weights=w_s), midranks(b_arr, weights=w_s), w_s)


def kendall_tau(
    a: ArrayLike,
    b: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> jax.Array:
    """Kendall rank correlation coefficient (tau-b).

    ``(concordant - discordant) / sqrt((n0 - n1) * (n0 - n2))``, where ``n0`` is the number of
    pairs and ``n1``, ``n2`` are the pairs tied in ``a`` and in ``b``. Without ties this is
    ``(concordant - discordant) / n0``, tau-a.

    **Weights are frequency weights and enter per pair.** Kendall's tau is a statistic over
    pairs, so a per-element weight lifts to the pair weight ``w_i * w_j``, forced by the
    statistic's own shape. Measured over 60 fixtures,
    20 of them carrying ties, integer weights reproduce physically replicating each element
    ``w_i`` times to within 2.2e-16 of ``scipy.stats.kendalltau``. That equivalence is what
    makes these frequency weights rather than a convention; R's ``mariposa`` ships the same
    quantity as an exact frequency-weighted tau-b.

    The tie correction needs no separate term, which is not obvious. Replicating element
    ``i`` creates ``w_i * (w_i - 1) / 2`` pairs tied in **both** variables, and those add
    equally to the pair total and to both tie totals, so they cancel out of ``(n0 - n1)``
    and ``(n0 - n2)``. A test pins the cancellation, because adding the within-element pairs
    back also reproduces replication and would make the omission look like a bug.

    A mask excludes an element by giving it zero weight, which removes every pair that
    element belongs to, so masking equals computing the statistic on the subset.

    The unweighted branch is kept for **compiled size, not for compatibility**: the two
    branches agree on value at every size measured, but routing the default through a
    pair-weight matrix of ones costs 38 fusions against 18, roughly double, on the most
    expensive function in this module. Two plausible justifications for the branch are
    wrong, and are recorded so they are not re-derived: it is not that float32 loses
    exactness summing a matrix of ones (measured exact at n=8192, past the 2**24 integer
    ceiling), and it is not that the values would otherwise drift.

    Note:
        Direction: HIGHER (1.0 = perfect agreement).
        Range: [-1, 1].
        Cost: O(n^2) in time and memory, weighted or not, because it materialises the
        pairwise difference matrices.

    Args:
        a: First variable.
        b: Second variable.
        mask: Elements to keep (boolean, broadcastable), or ``None`` for all.
        weights: Element frequency weights (broadcastable), or ``None`` for unit weights.

    Returns:
        Kendall tau as a scalar value; ``NaN`` for a selection with no members.

    Raises:
        ValueError: If ``a`` and ``b`` have different element counts.

    Examples:
        >>> import jax.numpy as jnp
        >>> kendall_tau(jnp.array([1.0, 2.0, 3.0]),
        ...             jnp.array([1.0, 2.0, 3.0]))
        1.0
    """
    a_raw = jnp.asarray(a)
    b_raw = jnp.asarray(b)
    out_dtype = working_float_dtype(a_raw.dtype, b_raw.dtype)
    a_flat = a_raw.ravel()
    b_flat = b_raw.ravel()
    a_arr = a_flat if a_flat.dtype == out_dtype else a_flat.astype(out_dtype)
    b_arr = b_flat if b_flat.dtype == out_dtype else b_flat.astype(out_dtype)
    if a_arr.size != b_arr.size:
        raise ValueError(f"Shape mismatch: a has {a_arr.size} elements, b has {b_arr.size}")
    n = a_arr.shape[0]
    if mask is None and weights is None and n == 0:
        return jnp.array(jnp.nan, dtype=out_dtype)

    # Fold the mask and weights first, where there are any, and neutralise the excluded
    # elements before the differences are formed. Doing it afterwards would mean every
    # pair an excluded element belongs to carries its NaN, and the gradient would keep it
    # even once the value was repaired.
    pair_scale = (
        None
        if mask is None and weights is None
        else sample_weights(mask, weights, a_raw.shape, dtype=out_dtype).ravel()
    )
    if pair_scale is not None:
        flat_mask = (
            None if mask is None else jnp.broadcast_to(as_bool_mask(mask), a_raw.shape).ravel()
        )
        given = None if weights is None else pair_scale
        a_arr = substitute_excluded(a_arr, flat_mask, given)
        b_arr = substitute_excluded(b_arr, flat_mask, given)

    # Overflow-free pairwise sign comparisons (avoiding a_i - a_j overflow near finfo.max).
    zero = out_dtype.type(0.0)
    one = out_dtype.type(1.0)
    a_gt = a_arr[:, None] > a_arr[None, :]
    a_lt = a_arr[:, None] < a_arr[None, :]
    b_gt = b_arr[:, None] > b_arr[None, :]
    b_lt = b_arr[:, None] < b_arr[None, :]
    a_eq = a_arr[:, None] == a_arr[None, :]
    b_eq = b_arr[:, None] == b_arr[None, :]
    # Infinities carry an order in rank statistics (matching scipy.stats.kendalltau); only NaN
    # makes a pair undefined.
    a_not_nan = ~jnp.isnan(a_arr)
    b_not_nan = ~jnp.isnan(b_arr)
    a_sign = jnp.where(
        a_not_nan[:, None] & a_not_nan[None, :],
        jnp.where(a_gt, one, jnp.where(a_lt, -one, zero)),
        jnp.nan,
    )
    b_sign = jnp.where(
        b_not_nan[:, None] & b_not_nan[None, :],
        jnp.where(b_gt, one, jnp.where(b_lt, -one, zero)),
        jnp.nan,
    )

    # Upper triangle only (avoid double counting and diagonal)
    upper = jnp.triu(jnp.ones((n, n), dtype=jnp.bool_), k=1)
    agreement = a_sign * b_sign

    if pair_scale is None:
        concordant_minus_discordant = jnp.sum(jnp.where(upper, agreement, zero))
        total_pairs = out_dtype.type(n * (n - 1) / 2)
        tied_in_a = jnp.sum(upper & a_eq).astype(out_dtype)
        tied_in_b = jnp.sum(upper & b_eq).astype(out_dtype)
        untied_sq = (total_pairs - tied_in_a) * (total_pairs - tied_in_b)
        valid = untied_sq > zero
        safe_untied = jnp.where(valid, safe_root(untied_sq), one)
        return nan_when_false(valid, concordant_minus_discordant / safe_untied)

    # Scale pair weights by a power of two so scaling all weights by 1e-9 leaves tau-b exact.
    w_s, _, has_weight = _normalize_weights(pair_scale)
    pair_weight = jnp.where(upper, w_s[:, None] * w_s[None, :], zero)
    concordant_minus_discordant = jnp.sum(pair_weight * agreement)
    total_pairs = jnp.sum(pair_weight)
    tied_in_a = jnp.sum(jnp.where(a_eq, pair_weight, zero))
    tied_in_b = jnp.sum(jnp.where(b_eq, pair_weight, zero))
    untied_sq = (total_pairs - tied_in_a) * (total_pairs - tied_in_b)
    valid = has_weight & (untied_sq > zero)
    safe_untied = jnp.where(valid, safe_root(untied_sq), one)
    return nan_when_false(valid, concordant_minus_discordant / safe_untied)


@jax.jit(inline=True)
def _unweighted_concordance(a_raw: jax.Array, b_raw: jax.Array) -> jax.Array:
    """Compiled unweighted Lin's concordance correlation using a shared power-of-two scale."""
    a_arr, b_arr = _flatten_working_pair(a_raw, b_raw)
    out_dtype = a_arr.dtype
    zero = out_dtype.type(0.0)
    one = out_dtype.type(1.0)
    two = out_dtype.type(2.0)
    hi_a, lo_a = jnp.max(a_arr), jnp.min(a_arr)
    hi_b, lo_b = jnp.max(b_arr), jnp.min(b_arr)
    max_abs = jnp.maximum(
        jnp.maximum(jnp.abs(hi_a), jnp.abs(lo_a)),
        jnp.maximum(jnp.abs(hi_b), jnp.abs(lo_b)),
    )
    joint_divisor = pow2_divisor(max_abs)
    inv_joint = one / joint_divisor
    a_const = (hi_a * inv_joint) - (lo_a * inv_joint) == zero
    b_const = (hi_b * inv_joint) - (lo_b * inv_joint) == zero
    a_centered, mean_a_s, _, _ = _scaled_centered(a_arr, divisor=joint_divisor, is_constant=a_const)
    b_centered, mean_b_s, _, _ = _scaled_centered(b_arr, divisor=joint_divisor, is_constant=b_const)
    var_a = jnp.where(a_const, zero, jnp.mean(jnp.square(a_centered)))
    var_b = jnp.where(b_const, zero, jnp.mean(jnp.square(b_centered)))
    cov = jnp.where(a_const | b_const, zero, jnp.mean(a_centered * b_centered))
    # Difference computed directly on scaled inputs so large offsets cancel cleanly.
    mean_diff = jnp.mean(a_arr * inv_joint - b_arr * inv_joint)
    denom = var_a + var_b + jnp.square(mean_diff)
    both_same_const = a_const & b_const & (mean_a_s.reshape(()) == mean_b_s.reshape(()))
    valid = (~both_same_const) & (denom != zero)
    safe_denom = jnp.where(valid, denom, one)
    return nan_when_false(valid, two * cov / safe_denom)


@jax.jit(inline=True)
def _weighted_concordance_core(a_sub: jax.Array, b_sub: jax.Array, w: jax.Array) -> jax.Array:
    """Compiled weighted Lin's concordance correlation after excluded substitution."""
    out_dtype = a_sub.dtype
    zero = out_dtype.type(0.0)
    one = out_dtype.type(1.0)
    two = out_dtype.type(2.0)
    w_s, w_sum, has_weight = _normalize_weights(w)
    active = w_s > zero
    inf = jnp.asarray(jnp.inf, dtype=out_dtype)
    hi_a = jnp.max(jnp.where(active, a_sub, -inf))
    lo_a = jnp.min(jnp.where(active, a_sub, inf))
    hi_b = jnp.max(jnp.where(active, b_sub, -inf))
    lo_b = jnp.min(jnp.where(active, b_sub, inf))
    max_abs = jnp.where(
        has_weight,
        jnp.maximum(
            jnp.maximum(jnp.abs(hi_a), jnp.abs(lo_a)),
            jnp.maximum(jnp.abs(hi_b), jnp.abs(lo_b)),
        ),
        zero,
    )
    joint_divisor = pow2_divisor(max_abs)
    inv_joint = one / joint_divisor
    a_const = has_weight & ((hi_a * inv_joint) - (lo_a * inv_joint) == zero)
    b_const = has_weight & ((hi_b * inv_joint) - (lo_b * inv_joint) == zero)
    a_centered, mean_a_s, _, _ = _scaled_centered(
        a_sub,
        weights=w_s,
        weight_sum=w_sum,
        has_weight=has_weight,
        divisor=joint_divisor,
        is_constant=a_const,
    )
    b_centered, mean_b_s, _, _ = _scaled_centered(
        b_sub,
        weights=w_s,
        weight_sum=w_sum,
        has_weight=has_weight,
        divisor=joint_divisor,
        is_constant=b_const,
    )
    safe_w_sum = jnp.where(has_weight, w_sum, one)
    var_a = jnp.where(a_const, zero, jnp.sum(w_s * jnp.square(a_centered)) / safe_w_sum)
    var_b = jnp.where(b_const, zero, jnp.sum(w_s * jnp.square(b_centered)) / safe_w_sum)
    cov = jnp.where(a_const | b_const, zero, jnp.sum(w_s * a_centered * b_centered) / safe_w_sum)
    mean_diff = jnp.sum(w_s * (a_sub * inv_joint - b_sub * inv_joint)) / safe_w_sum
    denom = var_a + var_b + jnp.square(mean_diff)
    both_same_const = a_const & b_const & (mean_a_s.reshape(()) == mean_b_s.reshape(()))
    valid = has_weight & (~both_same_const) & (denom != zero)
    safe_denom = jnp.where(valid, denom, one)
    return nan_when_false(valid, two * cov / safe_denom)


def concordance_correlation(
    a: ArrayLike,
    b: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> jax.Array:
    """Lin's concordance correlation coefficient.

    Measures agreement (not just correlation). Penalizes deviations
    from the identity line, unlike Pearson which only measures
    linear association.

    Note:
        Direction: HIGHER (1.0 = perfect agreement).
        Range: [-1, 1].
        CCC <= |Pearson r|. Equal only when means and variances match.

    With ``weights`` all four moments are weighted -- both means, both variances and the
    covariance -- which is Lin's coefficient computed on the weighted sample. Equal weights
    reproduce the unweighted value to within four float32 ULP, measured at 2.384e-07 over
    2,160 cases, rather than exactly: the unweighted path is a ``jnp.var``/``jnp.mean``
    expression, which keeps the default's published value stable and is not bitwise the same
    expression as a weighted sum over its own total.
    ``r_squared`` and ``pearson_correlation`` are bit-exact on the same grid; this one
    cannot be, and a test records the bound.

    No ``reduction`` or ``axis``: the coefficient is a ratio of reductions over the whole
    sample, so there is no per-element value to return.

    Args:
        a: First variable.
        b: Second variable.
        mask: Elements to keep (boolean, broadcastable), or ``None`` for all.
        weights: Element weights (broadcastable), or ``None`` for unit weights.

    Returns:
        Concordance correlation as a scalar value; ``NaN`` for a selection with no
        members.

    Raises:
        ValueError: If ``a`` and ``b`` have different element counts.

    Examples:
        >>> import jax.numpy as jnp
        >>> concordance_correlation(jnp.array([1.0, 2.0, 3.0]),
        ...                         jnp.array([1.0, 2.0, 3.0]))
        1.0
    """
    a_raw = jnp.asarray(a)
    b_raw = jnp.asarray(b)
    if a_raw.size != b_raw.size:
        raise ValueError(f"Shape mismatch: a has {a_raw.size} elements, b has {b_raw.size}")
    if mask is None and weights is None:
        if a_raw.size == 0:
            return jnp.array(jnp.nan, dtype=working_float_dtype(a_raw.dtype, b_raw.dtype))
        return _unweighted_concordance(a_raw, b_raw)

    a_arr, b_arr = _flatten_working_pair(a_raw, b_raw)
    return _weighted_concordance(a_arr, b_arr, a_raw.shape, mask, weights)


def _weighted_concordance(
    a_arr: jax.Array,
    b_arr: jax.Array,
    shape: tuple[int, ...],
    mask: ArrayLike | None,
    weights: ArrayLike | None,
) -> jax.Array:
    """Weighted/masked Lin's concordance correlation using a shared power-of-two scale."""
    out_dtype = a_arr.dtype
    w = sample_weights(mask, weights, shape, dtype=out_dtype).ravel()
    flat_mask = None if mask is None else jnp.broadcast_to(as_bool_mask(mask), shape).ravel()
    given = None if weights is None else w
    a_sub = substitute_excluded(a_arr, flat_mask, given)
    b_sub = substitute_excluded(b_arr, flat_mask, given)
    return _weighted_concordance_core(a_sub, b_sub, w)


# Minimum sample count for a defined sample Pearson correlation.
_MIN_CORRELATION_SAMPLES = 2


def _pearson_correlation_matrix(matrix: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Compute the feature Pearson correlation matrix and per-column validity mask.

    Delegates per-column scaling, corrected two-pass centring, and exact constancy
    detection to :func:`calibrax.metrics._utils._scaled_centered`, so arbitrary column
    scales, large offsets, and repeated non-dyadic values (such as ``0.1`` in float32)
    are handled accurately without overflow, underflow, or rounding drift. Constant or
    non-finite columns are zeroed before the matrix product so both the correlation
    matrix and its reverse-mode gradients stay finite everywhere; callers mask out
    invalid columns using the returned boolean vector.
    """
    all_finite = jnp.all(jnp.isfinite(matrix), axis=0)
    centered, _, _, is_constant = _scaled_centered(matrix, axis=0)
    sum_sq = jnp.sum(jnp.square(centered), axis=0)
    valid = all_finite & (~is_constant.reshape(-1)) & (sum_sq > 0.0) & jnp.isfinite(sum_sq)
    safe_std = jnp.where(valid, safe_root(sum_sq), jnp.ones_like(sum_sq))
    zero = jnp.zeros((), dtype=matrix.dtype)
    normed = jnp.where(valid[None, :], centered / safe_std[None, :], zero)
    corr = jnp.clip(jnp.matmul(normed.T, normed, precision=jax.lax.Precision.HIGHEST), -1.0, 1.0)
    return corr, valid


@jax.jit(inline=True)
def _correlation_preservation_core(real_raw: jax.Array, generated_raw: jax.Array) -> jax.Array:
    """Compiled correlation-preservation score over validated 2D feature matrices."""
    real_matrix, generated_matrix = _promote_working_float(real_raw, generated_raw)
    out_dtype = real_matrix.dtype
    n_features = real_matrix.shape[1]
    real_corr, valid_real = _pearson_correlation_matrix(real_matrix)
    generated_corr, valid_gen = _pearson_correlation_matrix(generated_matrix)

    off_diagonal = ~jnp.eye(n_features, dtype=jnp.bool_)
    defined = (
        off_diagonal
        & valid_real[:, None]
        & valid_real[None, :]
        & valid_gen[:, None]
        & valid_gen[None, :]
    )
    pair_scores = 1.0 - jnp.abs(real_corr - generated_corr) / 2.0
    weights = defined.astype(out_dtype)
    total_weight = jnp.sum(weights)
    safe_total = jnp.where(total_weight > 0.0, total_weight, jnp.ones((), dtype=out_dtype))
    zero = jnp.zeros((), dtype=out_dtype)
    mean_score = jnp.sum(jnp.where(defined, pair_scores, zero)) / safe_total
    return nan_when_empty(mean_score, weights)


def correlation_preservation(real: ArrayLike, generated: ArrayLike) -> jax.Array:
    """How closely generated data reproduces the feature correlations of real data.

    Scores each off-diagonal feature pair as ``1 - |r_real - r_generated| / 2``
    (SDMetrics ``CorrelationSimilarity``), which lies in ``[0, 1]`` with ``1.0``
    for identical correlations, ``0.5`` when a unit correlation collapses to zero,
    and ``0.0`` for opposite signs. Any pair involving a constant or non-finite
    column in either dataset has an undefined correlation and is omitted from the
    average; when fewer than two features exist, fewer than two samples are
    provided, or no off-diagonal pair is defined, returns ``NaN``.

    Note:
        Direction: HIGHER (1.0 = identical correlation structure).
        Range: [0, 1]; ``NaN`` when no off-diagonal feature pair is defined.

    Args:
        real: Real records with shape ``(n_real, n_features)``.
        generated: Generated records with shape ``(n_generated, n_features)``.

    Returns:
        Scalar preservation score as a JAX array, or ``NaN`` when undefined.

    Raises:
        ValueError: If either input is not two-dimensional or the feature
            dimensions differ.
    """
    real_raw = jnp.asarray(real)
    generated_raw = jnp.asarray(generated)
    if real_raw.ndim != _FEATURE_MATRIX_NDIM or generated_raw.ndim != _FEATURE_MATRIX_NDIM:
        msg = f"records must be 2-dimensional, got {real_raw.shape} and {generated_raw.shape}"
        raise ValueError(msg)
    if real_raw.shape[1] != generated_raw.shape[1]:
        msg = (
            "real and generated records must share their feature dimension: "
            f"{real_raw.shape[1]} != {generated_raw.shape[1]}"
        )
        raise ValueError(msg)
    if (
        real_raw.shape[1] < _MIN_CORRELATED_FEATURES
        or real_raw.shape[0] < _MIN_CORRELATION_SAMPLES
        or generated_raw.shape[0] < _MIN_CORRELATION_SAMPLES
    ):
        return jnp.array(jnp.nan, dtype=working_float_dtype(real_raw.dtype, generated_raw.dtype))
    return _correlation_preservation_core(real_raw, generated_raw)


@functools.partial(jax.jit, inline=True, static_argnames=("max_lag",))
def _autocorrelation_core(series_raw: jax.Array, max_lag: int) -> jax.Array:
    """Compiled batch autocorrelation over validated 3D sequences."""
    dtype = working_float_dtype(series_raw.dtype)
    data = series_raw if series_raw.dtype == dtype else series_raw.astype(dtype)
    # One shared power-of-two scale across the batch preserves relative sequence weights while
    # two-pass centring per sequence removes constant offsets without rounding drift.
    zero = dtype.type(0.0)
    one = dtype.type(1.0)
    hi = jnp.max(data, axis=1, keepdims=True)
    lo = jnp.min(data, axis=1, keepdims=True)
    batch_divisor = pow2_divisor(jnp.max(jnp.maximum(jnp.abs(hi), jnp.abs(lo))))
    inv_batch = one / batch_divisor
    is_const = (hi * inv_batch) - (lo * inv_batch) == zero
    centred, _, _, _ = _scaled_centered(
        data, divisor=batch_divisor, is_constant=is_const, axis=1, zero_constant=True
    )
    # Each lag reads the same centred series; without this the CPU compiler recomputes it per lag.
    centred = jax.lax.optimization_barrier(centred)
    values = [jnp.mean(jnp.square(centred))]
    values.extend(jnp.mean(centred[:, :-lag, :] * centred[:, lag:, :]) for lag in range(1, max_lag))
    function = jnp.stack(values)
    # Test != 0 rather than > 0 so NaN/Inf propagate as NaN instead of taking the zero branch.
    nonzero = function[0] != zero
    safe_f0 = jnp.where(nonzero, function[0], one)
    return jnp.where(nonzero, function / safe_f0, jnp.zeros_like(function))


def autocorrelation(series: ArrayLike, *, max_lag: int) -> jax.Array:
    """Autocorrelation function of a batch of sequences, averaged over batch and features.

    Sequences are centred per sequence; the lag-``k`` value is the mean product of
    the series with itself shifted by ``k``, normalised by the lag-0 value so the
    function starts at 1.

    Compiled as a single ``@jax.jit(inline=True)`` kernel with
    :func:`jax.lax.optimization_barrier` on the centred series so the CPU compiler
    does not recompute centring for each lag. At large CPU sizes (1,000,000 elements,
    8 lags in ``float32``), the single compiled call remains somewhat slower than
    separate eager dispatch (about 8 ms against 6 ms), while GPU eager time drops from
    2.86 ms to 0.15-0.29 ms.

    Args:
        series: Sequences with shape ``(batch, sequence, features)``.
        max_lag: Number of lags to return, lag 0 included.

    Returns:
        Autocorrelation values with shape ``(max_lag,)``.

    Raises:
        ValueError: If ``max_lag`` exceeds the sequence length or is not positive.
    """
    data_raw = jnp.asarray(series)
    if data_raw.ndim != _SERIES_NDIM:
        msg = f"series must have shape (batch, sequence, features), got {data_raw.shape}"
        raise ValueError(msg)
    sequence_length = data_raw.shape[1]
    valid_max_lag = validate_positive_int(max_lag, "max_lag")
    if valid_max_lag > sequence_length:
        msg = (
            f"max_lag must be between 1 and the sequence length ({sequence_length}), got {max_lag}"
        )
        raise ValueError(msg)
    return _autocorrelation_core(data_raw, valid_max_lag)


@jax.jit(inline=True)
def _skewness_core(data_raw: jax.Array) -> jax.Array:
    """Compiled third standardised moment preserving two-pass scaling."""
    values_raw = data_raw.ravel()
    out_dtype = working_float_dtype(values_raw.dtype)
    values = values_raw if values_raw.dtype == out_dtype else values_raw.astype(out_dtype)
    zero = out_dtype.type(0.0)
    one = out_dtype.type(1.0)
    centered, _, _, is_const = _scaled_centered(values)
    res_scale = pow2_divisor(jnp.max(jnp.abs(centered)))
    res = centered / res_scale
    m2 = jnp.mean(jnp.square(res))
    m3 = jnp.mean(res * jnp.square(res))
    valid = (~is_const.reshape(())) & (m2 != zero)
    safe_m2 = jnp.where(valid, m2, one)
    denom = safe_m2 * safe_root(safe_m2)
    return nan_when_false(valid, m3 / denom)


def skewness(data: ArrayLike) -> jax.Array:
    """Skewness of a sample: the third standardised moment.

    Uses power-of-two scaling and corrected two-pass centring (Chan, Golub & LeVeque
    1983) followed by power-of-two residual rescaling so the statistic is invariant to
    input scale and large constant offsets.

    Note:
        Direction: INFO (0 for a symmetric sample; positive for a right tail).
        Range: (-inf, inf). Returns ``NaN`` with exact zero gradient for a constant
        or empty sample, matching ``scipy.stats.skew``.

    Args:
        data: Sample values of any shape; all elements are pooled.

    Returns:
        Scalar skewness as a JAX array; ``NaN`` for a constant or empty sample.
    """
    data_raw = jnp.asarray(data)
    if data_raw.size == 0:
        return jnp.array(jnp.nan, dtype=working_float_dtype(data_raw.dtype))
    return _skewness_core(data_raw)
