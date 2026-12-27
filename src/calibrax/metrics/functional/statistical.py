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

import jax
import jax.numpy as jnp
from jax.scipy.stats import rankdata
from jax.typing import ArrayLike
from substrax.math import as_bool_mask, working_float_dtype
from substrax.validation import validate_positive_int

from calibrax.metrics._utils import (
    _EPSILON,
    _FEATURE_MATRIX_NDIM,
    _MIN_CORRELATED_FEATURES,
    _promote_working_float,
    _SERIES_NDIM,
    nan_when_empty,
    safe_root,
    sample_weights,
    substitute_excluded,
    weighted_mean,
)
from calibrax.statistics.ranks import midranks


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
        Range: [-1, 1].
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
    out_dtype = working_float_dtype(a_raw.dtype, b_raw.dtype)
    a_flat = a_raw.ravel()
    b_flat = b_raw.ravel()
    a_arr = a_flat if a_flat.dtype == out_dtype else a_flat.astype(out_dtype)
    b_arr = b_flat if b_flat.dtype == out_dtype else b_flat.astype(out_dtype)
    if a_arr.size != b_arr.size:
        raise ValueError(f"Shape mismatch: a has {a_arr.size} elements, b has {b_arr.size}")
    if mask is None and weights is None:
        if a_arr.size == 0:
            return jnp.array(jnp.nan, dtype=out_dtype)
        # The unweighted path expresses "no weights" by not having any, rather than by
        # multiplying through a vector of ones. Both the cost and the answer turn on that:
        # routing it through `sample_weights` and `weighted_mean` moved the result by up to
        # 1 float32 ULP against the pre-weights implementation, and took one eager call from
        # 462 Python-level calls to 1014 -- on the branch every existing caller takes. The
        # suite's one benchmark covers `mse`, so nothing caught it.
        a_centered = a_arr - jnp.mean(a_arr)
        b_centered = b_arr - jnp.mean(b_arr)
        cov = jnp.sum(a_centered * b_centered)
        return cov / (
            safe_root(jnp.sum(jnp.square(a_centered))) * safe_root(jnp.sum(jnp.square(b_centered)))
            + _EPSILON
        )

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
    a_centered = a_f - weighted_mean(a_f, w_f)
    b_centered = b_f - weighted_mean(b_f, w_f)
    cov = jnp.sum(w_f * a_centered * b_centered)
    # The guarded root, because an empty selection or a constant input drives these sums
    # to zero, where the plain root's derivative is infinite and `d/dw` comes back non-finite
    # in every entry -- including the elements that were not the problem. The value is the
    # same number at every input; only the derivative at zero differs.
    std_a = safe_root(jnp.sum(w_f * jnp.square(a_centered)))
    std_b = safe_root(jnp.sum(w_f * jnp.square(b_centered)))
    return nan_when_empty(cov / (std_a * std_b + _EPSILON), w_f)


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
    return _weighted_pearson(midranks(a_arr, weights=w), midranks(b_arr, weights=w), w)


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

    # Pairwise comparisons using broadcasting
    a_diff = a_arr[:, None] - a_arr[None, :]  # (n, n)
    b_diff = b_arr[:, None] - b_arr[None, :]  # (n, n)

    # Upper triangle only (avoid double counting and diagonal)
    upper = jnp.triu(jnp.ones((n, n), dtype=jnp.bool_), k=1)
    agreement = jnp.sign(a_diff) * jnp.sign(b_diff)

    if pair_scale is None:
        concordant_minus_discordant = jnp.sum(jnp.where(upper, agreement, 0.0))
        total_pairs = n * (n - 1) / 2
        tied_in_a = jnp.sum(upper & (a_diff == 0)).astype(out_dtype)
        tied_in_b = jnp.sum(upper & (b_diff == 0)).astype(out_dtype)
        # Spelled exactly as it was before the weighted path existed, and kept in this
        # branch rather than shared below, so the unweighted compiled graph does not move.
        # Nothing here can reach the root's singularity: `total_pairs` is a positive
        # constant and the tie counts are integers below it unless every pair is tied, which
        # needs a constant input, and a constant input has no unweighted caller to serve.
        untied_pairs = jnp.sqrt((total_pairs - tied_in_a) * (total_pairs - tied_in_b))
    else:
        # One weight per pair, zero wherever either element is excluded, so a masked element
        # leaves every pair it belongs to out of all three totals at once. Folded at the
        # input's own shape then flattened, so the pair weights line up with the flattened
        # elements however the caller shaped them.
        pair_weight = jnp.where(upper, pair_scale[:, None] * pair_scale[None, :], 0.0)
        concordant_minus_discordant = jnp.sum(pair_weight * agreement)
        total_pairs = jnp.sum(pair_weight)
        tied_in_a = jnp.sum(jnp.where(a_diff == 0, pair_weight, 0.0))
        tied_in_b = jnp.sum(jnp.where(b_diff == 0, pair_weight, 0.0))
        # The guarded root here, where all three totals are weighted sums that an empty
        # selection drives to zero together. A constant input reaches it exactly as well:
        # every pair is tied, so `total_pairs - tied_in_b` is zero rather than merely small.
        untied_pairs = safe_root((total_pairs - tied_in_a) * (total_pairs - tied_in_b))
        return nan_when_empty(concordant_minus_discordant / (untied_pairs + _EPSILON), pair_scale)

    return concordant_minus_discordant / (untied_pairs + _EPSILON)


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
    a_arr = a_raw.ravel()
    b_arr = jnp.asarray(b).ravel()
    if a_arr.size != b_arr.size:
        raise ValueError(f"Shape mismatch: a has {a_arr.size} elements, b has {b_arr.size}")
    if mask is None and weights is None:
        if a_arr.size == 0:
            return jnp.array(jnp.nan, dtype=working_float_dtype(a_arr.dtype, b_arr.dtype))
        # As in `pearson_correlation`: the ones vector is neither free nor bit-neutral.
        # Measured against the pre-weights implementation, routing this path through it
        # moved the result by up to 2 float32 ULP and took an eager call from 424
        # Python-level calls to 1239.
        mean_a = jnp.mean(a_arr)
        mean_b = jnp.mean(b_arr)
        cov = jnp.mean((a_arr - mean_a) * (b_arr - mean_b))
        denom = jnp.var(a_arr) + jnp.var(b_arr) + (mean_a - mean_b) ** 2
        return 2.0 * cov / (denom + _EPSILON)

    w = sample_weights(mask, weights, a_raw.shape).ravel()
    flat_mask = None if mask is None else jnp.broadcast_to(as_bool_mask(mask), a_raw.shape).ravel()
    # Before any arithmetic, so an excluded NaN reaches neither the moments nor the
    # gradient. The unweighted path returned above, so this always has work to do.
    given = None if weights is None else w
    a_arr = substitute_excluded(a_arr, flat_mask, given)
    b_arr = substitute_excluded(b_arr, flat_mask, given)
    total = jnp.sum(w) + _EPSILON
    mean_a = weighted_mean(a_arr, w)
    mean_b = weighted_mean(b_arr, w)
    var_a = jnp.sum(w * (a_arr - mean_a) ** 2) / total
    var_b = jnp.sum(w * (b_arr - mean_b) ** 2) / total
    cov = jnp.sum(w * (a_arr - mean_a) * (b_arr - mean_b)) / total
    denom = var_a + var_b + (mean_a - mean_b) ** 2
    return nan_when_empty(2.0 * cov / (denom + _EPSILON), w)


# Minimum sample count for a defined sample Pearson correlation.
_MIN_CORRELATION_SAMPLES = 2


def _pearson_correlation_matrix(matrix: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Compute the feature Pearson correlation matrix and per-column validity mask.

    Constancy is decided by exact column equality (``max == min`` per column, matching
    ``scipy.stats.pearsonr``) rather than centred sum of squares, so repeated non-dyadic
    values (such as ``0.1`` in float32) are always recognised as constant regardless of
    row count. Constant or non-finite columns are zeroed before the matrix product so both
    the correlation matrix and its reverse-mode gradients stay finite everywhere; callers
    mask out invalid columns using the returned boolean vector.
    """
    all_finite = jnp.all(jnp.isfinite(matrix), axis=0)
    non_constant = jnp.max(matrix, axis=0) != jnp.min(matrix, axis=0)
    centered = matrix - jnp.mean(matrix, axis=0, keepdims=True)
    sum_sq = jnp.sum(jnp.square(centered), axis=0)
    valid = all_finite & non_constant & (sum_sq > 0.0) & jnp.isfinite(sum_sq)
    safe_std = jnp.where(valid, safe_root(sum_sq), jnp.ones_like(sum_sq))
    zero = jnp.zeros((), dtype=matrix.dtype)
    normed = jnp.where(valid[None, :], centered / safe_std[None, :], zero)
    corr = jnp.clip(normed.T @ normed, -1.0, 1.0)
    return corr, valid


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
    real_matrix, generated_matrix = _promote_working_float(
        jnp.asarray(real), jnp.asarray(generated)
    )
    if real_matrix.ndim != _FEATURE_MATRIX_NDIM or generated_matrix.ndim != _FEATURE_MATRIX_NDIM:
        msg = f"records must be 2-dimensional, got {real_matrix.shape} and {generated_matrix.shape}"
        raise ValueError(msg)
    if real_matrix.shape[1] != generated_matrix.shape[1]:
        msg = (
            "real and generated records must share their feature dimension: "
            f"{real_matrix.shape[1]} != {generated_matrix.shape[1]}"
        )
        raise ValueError(msg)
    out_dtype = real_matrix.dtype
    n_features = real_matrix.shape[1]
    if (
        n_features < _MIN_CORRELATED_FEATURES
        or real_matrix.shape[0] < _MIN_CORRELATION_SAMPLES
        or generated_matrix.shape[0] < _MIN_CORRELATION_SAMPLES
    ):
        return jnp.array(jnp.nan, dtype=out_dtype)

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


def autocorrelation(series: ArrayLike, *, max_lag: int) -> jax.Array:
    """Autocorrelation function of a batch of sequences, averaged over batch and features.

    Sequences are centred per sequence; the lag-``k`` value is the mean product of
    the series with itself shifted by ``k``, normalised by the lag-0 value so the
    function starts at 1.

    Args:
        series: Sequences with shape ``(batch, sequence, features)``.
        max_lag: Number of lags to return, lag 0 included.

    Returns:
        Autocorrelation values with shape ``(max_lag,)``.

    Raises:
        ValueError: If ``max_lag`` exceeds the sequence length or is not positive.
    """
    data = jnp.asarray(series, dtype=jnp.float32)
    if data.ndim != _SERIES_NDIM:
        msg = f"series must have shape (batch, sequence, features), got {data.shape}"
        raise ValueError(msg)
    sequence_length = data.shape[1]
    valid_max_lag = validate_positive_int(max_lag, "max_lag")
    if valid_max_lag > sequence_length:
        msg = (
            f"max_lag must be between 1 and the sequence length ({sequence_length}), got {max_lag}"
        )
        raise ValueError(msg)
    centred = data - jnp.mean(data, axis=1, keepdims=True)
    values = [jnp.mean(centred**2)]
    values.extend(
        jnp.mean(centred[:, :-lag, :] * centred[:, lag:, :]) for lag in range(1, valid_max_lag)
    )
    function = jnp.stack(values)
    return jnp.where(function[0] > 0.0, function / (function[0] + _EPSILON), function)


def skewness(data: ArrayLike) -> jax.Array:
    """Skewness of a sample: the third standardised moment.

    Note:
        Direction: INFO (0 for a symmetric sample; positive for a right tail).
        Range: (-inf, inf).

    Args:
        data: Sample values of any shape; all elements are pooled.

    Returns:
        Scalar skewness as a JAX array; ``0.0`` for a constant sample.
    """
    values = jnp.asarray(data, dtype=jnp.float32).ravel()
    mean = jnp.mean(values)
    std = jnp.std(values)
    standardised = (values - mean) / jnp.where(std > 0.0, std, 1.0)
    return jnp.where(std > 0.0, jnp.mean(standardised**3), 0.0)
