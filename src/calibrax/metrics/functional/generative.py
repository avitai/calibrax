"""Sample-based evaluation of generative models: fidelity, diversity and record similarity.

All functions take feature matrices ``(n_samples, n_features)`` of real and
generated samples (raw values or the output of a feature extractor) and are pure
``jax.numpy`` computations.

References:
    * Kynkaanniemi et al. 2019, "Improved precision and recall metric for assessing
      generative models": k-nearest-neighbour manifold precision and recall.
    * Platzer and Reutterer 2021, "Holdout-Based Empirical Assessment of Mixed-Type
      Synthetic Data", Frontiers in Big Data (doi:10.3389/fdata.2021.679939):
      mixed-type record distance and holdout DCR comparison.
    * Yao et al. 2025, "The DCR Delusion: Measuring the Privacy Risk of Synthetic
      Data" (arXiv:2505.01524): distance-to-closest-record metrics are similarity
      checks, not privacy guarantees.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from substrax.control_flow import check_batch_size
from substrax.math import as_bool_mask, matrix_sqrtm, pow2_divisor
from substrax.validation import validate_positive_int

from calibrax.metrics._utils import (
    _EPSILON,
    _FEATURE_MATRIX_NDIM,
    _promote_working_float,
    safe_root,
)


# A sample covariance needs at least two samples; with one, the estimate divides by zero.
_MIN_COVARIANCE_SAMPLES = 2
# Default 2D tile side length for closest-record search: bounds temporary memory to
# O(chunk_size^2 * n_features) independent of table size while staying cache-friendly.
_DEFAULT_RECORD_CHUNK_SIZE = 512


def _prepare_feature_arrays(real: ArrayLike, generated: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """Validate two feature matrices are non-empty 2D with matching feature dimension.

    Promotes inputs through :func:`calibrax.metrics._utils._promote_working_float` so
    explicit ``float32`` stays ``float32``, narrow floats and integers upcast to
    ``float32``, and ``float64`` is preserved when ``jax.enable_x64(True)`` is active.

    Args:
        real: Real features with shape ``(n_real, n_features)``.
        generated: Generated features with shape ``(n_generated, n_features)``.

    Returns:
        Tuple of working-float JAX arrays ``(real, generated)``.

    Raises:
        ValueError: If either input is not two-dimensional, has zero samples or zero
            columns, or the feature dimensions differ.
    """
    real_features, generated_features = _promote_working_float(
        jnp.asarray(real), jnp.asarray(generated)
    )
    if (
        real_features.ndim != _FEATURE_MATRIX_NDIM
        or generated_features.ndim != _FEATURE_MATRIX_NDIM
    ):
        msg = (
            "features must be 2-dimensional (samples, features), got "
            f"{real_features.shape} and {generated_features.shape}"
        )
        raise ValueError(msg)
    if real_features.shape[1] != generated_features.shape[1]:
        msg = (
            "real and generated features must share their feature dimension: "
            f"{real_features.shape[1]} != {generated_features.shape[1]}"
        )
        raise ValueError(msg)
    if real_features.shape[1] == 0:
        msg = "features must contain at least one column, got 0"
        raise ValueError(msg)
    if real_features.shape[0] == 0 or generated_features.shape[0] == 0:
        msg = (
            "features must contain at least one sample on both sides, got "
            f"{real_features.shape[0]} and {generated_features.shape[0]}"
        )
        raise ValueError(msg)
    return real_features, generated_features


def _pairwise_squared_distances(query: jax.Array, data: jax.Array) -> jax.Array:
    """Squared Euclidean distances with shape ``(n_query, n_data)``."""
    return jnp.sum((query[:, None, :] - data[None, :, :]) ** 2, axis=-1)


def _nearest_neighbors(query: jax.Array, data: jax.Array, k: int) -> tuple[jax.Array, jax.Array]:
    """Distances and indices of the ``k`` nearest data points of each query point.

    Args:
        query: Query points with shape ``(n_query, n_features)``.
        data: Data points with shape ``(n_data, n_features)``.
        k: Number of neighbours; capped at ``n_data``.

    Returns:
        Tuple ``(distances, indices)`` with shape ``(n_query, min(k, n_data))``,
        sorted by increasing distance.
    """
    squared = _pairwise_squared_distances(query, data)
    indices = jnp.argsort(squared, axis=1)[:, : min(k, data.shape[0])]
    return safe_root(jnp.take_along_axis(squared, indices, axis=1)), indices


def _scale_feature_pair(
    queries: jax.Array, manifold: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Scale two feature clouds by a shared power of two and flag whether all entries are finite."""
    all_finite = jnp.all(jnp.isfinite(queries)) & jnp.all(jnp.isfinite(manifold))
    coord_scale = pow2_divisor(jnp.maximum(jnp.max(jnp.abs(queries)), jnp.max(jnp.abs(manifold))))
    return queries / coord_scale, manifold / coord_scale, all_finite


def _manifold_radii_unit(points: jax.Array, *, k: int) -> jax.Array:
    """``k``-th nearest other-point distance on an already-scaled feature matrix."""
    distances, _ = _nearest_neighbors(points, points, k + 1)
    return distances[:, k]


def manifold_radii(features: ArrayLike, *, k: int) -> jax.Array:
    """Distance from each point to its ``k``-th nearest other point.

    The radius of the ball that approximates the data manifold around each point in
    Kynkaanniemi et al. 2019; the point itself (distance zero) is excluded. Points are
    divided by a power of two before distance computation and the radii are scaled back,
    so extreme input scales do not underflow or overflow.

    Args:
        features: Points with shape ``(n_samples, n_features)``.
        k: Neighbour order, at least 1 and below ``n_samples``.

    Returns:
        Radii with shape ``(n_samples,)``.
    """
    (points,) = _promote_working_float(jnp.asarray(features))
    scale = pow2_divisor(jnp.max(jnp.abs(points)))
    return _manifold_radii_unit(points / scale, k=k) * scale


def _covered_fraction(queries: jax.Array, manifold: jax.Array, *, k: int) -> jax.Array:
    """Fraction of ``queries`` inside the k-NN manifold of ``manifold`` points.

    Both point clouds are scaled by one shared power of two before distance computation
    so coverage is invariant to feature units. Returns ``NaN`` if any feature is
    non-finite.
    """
    dtype = manifold.dtype
    q_s, m_s, all_finite = _scale_feature_pair(queries, manifold)
    radii = _manifold_radii_unit(m_s, k=k)
    distances, indices = _nearest_neighbors(q_s, m_s, 1)
    covered = jnp.mean((distances[:, 0] <= radii[indices[:, 0]]).astype(dtype))
    return jnp.where(all_finite, covered, jnp.asarray(jnp.nan, dtype=dtype))


def manifold_precision(real: ArrayLike, generated: ArrayLike, *, k: int = 3) -> jax.Array:  # noqa: DOC502  # raised by _prepare_feature_arrays
    """Fraction of generated samples inside the real k-NN manifold (fidelity).

    Note:
        Direction: HIGHER (1.0 = every generated sample looks real).
        Range: [0, 1].

    Args:
        real: Real features with shape ``(n_real, n_features)``.
        generated: Generated features with shape ``(n_generated, n_features)``.
        k: Neighbour order of the manifold estimate.

    Returns:
        Scalar precision as a JAX array.

    Raises:
        ValueError: If the feature matrices are not compatible.
    """
    real_features, generated_features = _prepare_feature_arrays(real, generated)
    return _covered_fraction(generated_features, real_features, k=k)


def manifold_recall(real: ArrayLike, generated: ArrayLike, *, k: int = 3) -> jax.Array:  # noqa: DOC502  # raised by _prepare_feature_arrays
    """Fraction of real samples inside the generated k-NN manifold (diversity).

    Note:
        Direction: HIGHER (1.0 = every real sample is covered).
        Range: [0, 1].

    Args:
        real: Real features with shape ``(n_real, n_features)``.
        generated: Generated features with shape ``(n_generated, n_features)``.
        k: Neighbour order of the manifold estimate.

    Returns:
        Scalar recall as a JAX array.

    Raises:
        ValueError: If the feature matrices are not compatible.
    """
    real_features, generated_features = _prepare_feature_arrays(real, generated)
    return _covered_fraction(real_features, generated_features, k=k)


def _density_weighted_coverage(queries: jax.Array, manifold: jax.Array, *, k: int) -> jax.Array:
    """Coverage of ``queries`` by the ``manifold`` balls, weighted by local density.

    Each query counts with the density ``1 / r_k`` of its nearest manifold point,
    normalised over the queries, so dense regions of the manifold dominate. Both point
    clouds are scaled by a shared power of two before distance computation and radii are
    scaled by their own power of two before inversion so the coverage is invariant under
    arbitrary rescaling of the feature space. Returns ``NaN`` if any feature is
    non-finite.
    """
    dtype = manifold.dtype
    zero = dtype.type(0.0)
    one = dtype.type(1.0)
    q_s, m_s, all_finite = _scale_feature_pair(queries, manifold)
    radii = _manifold_radii_unit(m_s, k=k)
    distances, indices = _nearest_neighbors(q_s, m_s, 1)
    nearest = indices[:, 0]
    nearest_radii = radii[nearest]
    r_scale = pow2_divisor(jnp.max(nearest_radii))
    r_scaled = nearest_radii / r_scale
    is_zero = r_scaled == zero
    has_zero = jnp.any(is_zero)
    inv_r = jnp.where(is_zero, zero, one / jnp.where(is_zero, one, r_scaled))
    inv_sum = jnp.sum(inv_r)
    zero_count = jnp.sum(is_zero.astype(dtype))
    weights = jnp.where(
        has_zero,
        is_zero.astype(dtype) / jnp.where(has_zero, zero_count, one),
        inv_r / jnp.where(inv_sum > zero, inv_sum, one),
    )
    inside = (distances[:, 0] <= nearest_radii).astype(dtype)
    return jnp.where(all_finite, jnp.sum(inside * weights), jnp.asarray(jnp.nan, dtype=dtype))


def density_weighted_precision(real: ArrayLike, generated: ArrayLike, *, k: int = 5) -> jax.Array:  # noqa: DOC502  # raised by _prepare_feature_arrays
    """Manifold precision weighted by the density of the real manifold.

    Generated samples whose nearest real point sits in a dense region weigh more,
    which makes the score robust to real outliers with large radii.

    Note:
        Direction: HIGHER.
        Range: [0, 1].

    Args:
        real: Real features with shape ``(n_real, n_features)``.
        generated: Generated features with shape ``(n_generated, n_features)``.
        k: Neighbour order of the density estimate.

    Returns:
        Scalar weighted precision as a JAX array.

    Raises:
        ValueError: If the feature matrices are not compatible.
    """
    real_features, generated_features = _prepare_feature_arrays(real, generated)
    return _density_weighted_coverage(generated_features, real_features, k=k)


def density_weighted_recall(real: ArrayLike, generated: ArrayLike, *, k: int = 5) -> jax.Array:  # noqa: DOC502  # raised by _prepare_feature_arrays
    """Manifold recall weighted by the density of the generated manifold.

    Note:
        Direction: HIGHER.
        Range: [0, 1].

    Args:
        real: Real features with shape ``(n_real, n_features)``.
        generated: Generated features with shape ``(n_generated, n_features)``.
        k: Neighbour order of the density estimate.

    Returns:
        Scalar weighted recall as a JAX array.

    Raises:
        ValueError: If the feature matrices are not compatible.
    """
    real_features, generated_features = _prepare_feature_arrays(real, generated)
    return _density_weighted_coverage(real_features, generated_features, k=k)


def _validate_categorical_mask(categorical: ArrayLike | None, n_features: int) -> jax.Array | None:
    """Validate optional boolean mask identifying categorical columns."""
    if categorical is None:
        return None
    mask = as_bool_mask(categorical)
    if mask.shape != (n_features,):
        msg = f"categorical mask must have shape ({n_features},), got {mask.shape}"
        raise ValueError(msg)
    return mask


def _column_ranges(reference: jax.Array) -> jax.Array:
    """Per-column ``nanmax - nanmin`` over finite entries; ``0.0`` if a column is all ``NaN``."""
    dtype = reference.dtype
    zero = jnp.zeros((), dtype=dtype)
    is_nan = jnp.isnan(reference)
    has_obs = jnp.any(~is_nan, axis=0)
    finfo = jnp.finfo(dtype)
    col_max = jnp.max(jnp.where(is_nan, jnp.asarray(finfo.min, dtype=dtype), reference), axis=0)
    col_min = jnp.min(jnp.where(is_nan, jnp.asarray(finfo.max, dtype=dtype), reference), axis=0)
    safe_max = jnp.where(has_obs, col_max, zero)
    safe_min = jnp.where(has_obs, col_min, zero)
    return safe_max - safe_min


def _record_block_distances_and_matches(
    gen_block: jax.Array,
    ref_block: jax.Array,
    *,
    is_exact: jax.Array,
    safe_range: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Per-pair mixed-type distance in ``[0, 1]`` and exact-match flags for one ``(q, r)`` tile.

    Follows SDMetrics ``dcr_utils._process_dcr_chunk`` for missing (``NaN``) cells:
    both missing scores ``0.0`` (and matches), one missing scores ``1.0`` (and does not
    match). Exact record equality is decided from per-column equality rather than float
    distance, so arbitrarily small numeric gaps never underflow into false matches.
    """
    dtype = gen_block.dtype
    one = jnp.ones((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)
    g_nan = jnp.isnan(gen_block)[:, None, :]
    r_nan = jnp.isnan(ref_block)[None, :, :]
    both_nan = g_nan & r_nan
    one_nan = g_nan ^ r_nan
    safe_g = jnp.where(g_nan, zero, gen_block[:, None, :])
    safe_r = jnp.where(r_nan, zero, ref_block[None, :, :])
    diff = jnp.abs(safe_g - safe_r)
    numeric = jnp.minimum(diff / safe_range[None, None, :], one)
    exact = (diff != zero).astype(dtype)
    finite_dist = jnp.where(is_exact[None, None, :], exact, numeric)
    col_dist = jnp.where(both_nan, zero, jnp.where(one_nan, one, finite_dist))
    pair_dist = jnp.mean(col_dist, axis=-1)
    col_equal = both_nan | ((~one_nan) & (safe_g == safe_r))
    pair_equal = jnp.all(col_equal, axis=-1)
    return pair_dist, pair_equal


def _closest_record_search_with_ranges(
    reference: jax.Array,
    generated: jax.Array,
    *,
    ranges: jax.Array,
    categorical: jax.Array | None,
    chunk_size: int | None,
) -> tuple[jax.Array, jax.Array]:
    """Per-record closest distance and exact-match flags via 2D tiling."""
    dtype = reference.dtype
    is_exact = (ranges == jnp.zeros((), dtype=dtype)) | ~jnp.isfinite(ranges)
    if categorical is not None:
        is_exact = is_exact | categorical
    safe_range = jnp.where(is_exact, jnp.ones_like(ranges), ranges)

    n_gen, n_features = generated.shape
    n_ref = reference.shape[0]
    if chunk_size is None or (chunk_size >= n_gen and chunk_size >= n_ref):
        dists, matches = _record_block_distances_and_matches(
            generated, reference, is_exact=is_exact, safe_range=safe_range
        )
        return jnp.min(dists, axis=-1), jnp.any(matches, axis=-1)

    rq = min(chunk_size, n_gen)
    rr = min(chunk_size, n_ref)
    nq = math.ceil(n_gen / rq)
    nr = math.ceil(n_ref / rr)
    pad_q = nq * rq - n_gen
    pad_r = nr * rr - n_ref

    gen_pad = (
        jnp.concatenate([generated, jnp.zeros((pad_q, n_features), dtype=dtype)], axis=0)
        if pad_q > 0
        else generated
    )
    ref_pad = (
        jnp.concatenate([reference, jnp.zeros((pad_r, n_features), dtype=dtype)], axis=0)
        if pad_r > 0
        else reference
    )
    ref_valid = (
        jnp.concatenate(
            [jnp.ones((n_ref,), dtype=jnp.bool_), jnp.zeros((pad_r,), dtype=jnp.bool_)],
            axis=0,
        )
        if pad_r > 0
        else jnp.ones((n_ref,), dtype=jnp.bool_)
    )

    gen_blocks = gen_pad.reshape(nq, rq, n_features)
    ref_blocks = ref_pad.reshape(nr, rr, n_features)
    valid_blocks = ref_valid.reshape(nr, rr)
    sentinel = jnp.asarray(2.0, dtype=dtype)

    def _one_query_block(gen_blk: jax.Array) -> tuple[jax.Array, jax.Array]:
        @jax.checkpoint
        def _step_ref(
            carry: tuple[jax.Array, jax.Array], ref_and_valid: tuple[jax.Array, jax.Array]
        ) -> tuple[tuple[jax.Array, jax.Array], None]:
            best_dist, has_match = carry
            ref_blk, rv_blk = ref_and_valid
            dists, matches = _record_block_distances_and_matches(
                gen_blk, ref_blk, is_exact=is_exact, safe_range=safe_range
            )
            dists = jnp.where(rv_blk[None, :], dists, sentinel)
            matches = matches & rv_blk[None, :]
            return (
                jnp.minimum(best_dist, jnp.min(dists, axis=-1)),
                has_match | jnp.any(matches, axis=-1),
            ), None

        init = (
            jnp.full((rq,), sentinel, dtype=dtype),
            jnp.zeros((rq,), dtype=jnp.bool_),
        )
        (best_dist, has_match), _ = jax.lax.scan(_step_ref, init, (ref_blocks, valid_blocks))
        return best_dist, has_match

    out_dists, out_matches = jax.lax.map(_one_query_block, gen_blocks)
    return out_dists.reshape(nq * rq)[:n_gen], out_matches.reshape(nq * rq)[:n_gen]


def closest_record_distances(  # noqa: DOC502  # raised by _prepare_feature_arrays / helpers
    reference: ArrayLike,
    generated: ArrayLike,
    *,
    categorical: ArrayLike | None = None,
    chunk_size: int | None = _DEFAULT_RECORD_CHUNK_SIZE,
) -> jax.Array:
    """Record-level distance from each generated record to its closest reference record.

    Computes the mixed-type Gower / SDMetrics per-column distance across the full
    record:

    - Numeric columns with positive reference range ``range_ref = nanmax(ref) - nanmin(ref)``
      contribute ``min(|x - y| / range_ref, 1.0)``, scaled from ``reference`` only.
    - Numeric columns with zero reference range and columns flagged in ``categorical``
      contribute ``0.0`` on exact equality and ``1.0`` otherwise.
    - Missing values (``NaN``) follow SDMetrics ``dcr_utils._process_dcr_chunk``: both
      missing scores ``0.0``, exactly one missing scores ``1.0``.
    - Per-column distances are averaged over all columns, so every record distance lies
      in ``[0, 1]`` independently of column count.

    Uses 2D tiling over ``(generated, reference)`` blocks of size ``chunk_size`` with
    ``@jax.checkpoint`` so peak temporary memory stays ``O(chunk_size^2 * n_features)``
    independent of table size.

    Note:
        Direction: HIGHER (0.0 = generated record has zero distance to a reference record).
        Range: [0, 1] per record.
        Caveat: Distance-to-closest-record metrics are empirical similarity checks, not
        privacy guarantees (Yao et al. 2025, arXiv:2505.01524).

    Args:
        reference: Reference records with shape ``(n_reference, n_features)``.
        generated: Generated records with shape ``(n_generated, n_features)``.
        categorical: Optional boolean mask of shape ``(n_features,)`` marking
            categorical columns evaluated by exact match. ``None`` treats all columns
            as numeric.
        chunk_size: Positive block size for 2D tiled search, or ``None`` for a single
            un-tiled block.

    Returns:
        Closest-record distances with shape ``(n_generated,)``.

    Raises:
        TypeError: If ``chunk_size`` is not ``None`` and not a plain integer.
        ValueError: If inputs are incompatible, empty, have zero columns, or
            ``categorical`` or ``chunk_size`` is invalid.
    """
    valid_chunk = check_batch_size(chunk_size)
    ref_arr, gen_arr = _prepare_feature_arrays(reference, generated)
    cat_mask = _validate_categorical_mask(categorical, ref_arr.shape[1])
    ranges = _column_ranges(ref_arr)
    distances, _ = _closest_record_search_with_ranges(
        ref_arr,
        gen_arr,
        ranges=ranges,
        categorical=cat_mask,
        chunk_size=valid_chunk,
    )
    return distances


def distance_to_closest_record(  # noqa: DOC502  # raised by closest_record_distances
    real: ArrayLike,
    generated: ArrayLike,
    *,
    categorical: ArrayLike | None = None,
    chunk_size: int | None = _DEFAULT_RECORD_CHUNK_SIZE,
) -> jax.Array:
    """Mean record-level distance from each generated record to its closest real record.

    Averages :func:`closest_record_distances` over all generated records using the
    mixed-type per-column distance scaled on ``real`` only.

    Note:
        Direction: HIGHER (0.0 = every generated record equals a real record across
        all columns).
        Range: [0, 1].
        Caveat: Distance-to-closest-record metrics are similarity checks, not privacy
        guarantees (Yao et al. 2025, arXiv:2505.01524); pair with :func:`dcr_share`
        against a holdout split for a calibrated overfitting check.

    Args:
        real: Real records with shape ``(n_real, n_features)``.
        generated: Generated records with shape ``(n_generated, n_features)``.
        categorical: Optional boolean mask of shape ``(n_features,)`` marking
            categorical columns evaluated by exact match.
        chunk_size: Positive block size for 2D tiled search, or ``None`` for a single
            block.

    Returns:
        Scalar mean closest-record distance in ``[0, 1]`` as a JAX array.

    Raises:
        TypeError: If ``chunk_size`` is not ``None`` and not a plain integer.
        ValueError: If inputs are incompatible, empty, or have zero columns.
    """
    return jnp.mean(
        closest_record_distances(real, generated, categorical=categorical, chunk_size=chunk_size)
    )


def memorization_rate(  # noqa: DOC502  # raised by _prepare_feature_arrays / helpers
    real: ArrayLike,
    generated: ArrayLike,
    *,
    categorical: ArrayLike | None = None,
    chunk_size: int | None = _DEFAULT_RECORD_CHUNK_SIZE,
) -> jax.Array:
    """Fraction of generated records that exactly match a real record in every column.

    Decided from per-column equality (including both-missing ``NaN`` cells, matching
    SDMetrics ``NewRowSynthesis`` / ``dcr_utils``) carried in the same 2D-tiled pass as
    :func:`closest_record_distances`, rather than testing ``d == 0`` on the float distance
    (which can underflow to zero when ``|x - y| / range_ref`` is below subnormal range).

    Note:
        Direction: LOWER (0.0 = no generated record duplicates a real record).
        Range: [0, 1].
        Caveat: Exact-match rate detects verbatim copying only and is not a general
        privacy guarantee (Yao et al. 2025, arXiv:2505.01524).

    Args:
        real: Real records with shape ``(n_real, n_features)``.
        generated: Generated records with shape ``(n_generated, n_features)``.
        categorical: Optional boolean mask of shape ``(n_features,)`` marking
            categorical columns.
        chunk_size: Positive block size for 2D tiled search, or ``None`` for a single
            block.

    Returns:
        Scalar exact-match rate in ``[0, 1]`` as a JAX array.

    Raises:
        TypeError: If ``chunk_size`` is not ``None`` and not a plain integer.
        ValueError: If inputs are incompatible, empty, or have zero columns.
    """
    valid_chunk = check_batch_size(chunk_size)
    ref_arr, gen_arr = _prepare_feature_arrays(real, generated)
    cat_mask = _validate_categorical_mask(categorical, ref_arr.shape[1])
    ranges = _column_ranges(ref_arr)
    _, exact_matches = _closest_record_search_with_ranges(
        ref_arr,
        gen_arr,
        ranges=ranges,
        categorical=cat_mask,
        chunk_size=valid_chunk,
    )
    return jnp.mean(exact_matches.astype(ref_arr.dtype))


def dcr_share(  # noqa: DOC502, DOC503  # TypeError raised by check_batch_size
    train: ArrayLike,
    holdout: ArrayLike,
    generated: ArrayLike,
    *,
    categorical: ArrayLike | None = None,
    chunk_size: int | None = _DEFAULT_RECORD_CHUNK_SIZE,
) -> jax.Array:
    """Share of generated records closer to the training set than to a holdout set.

    Computes ``mean(d_train < d_holdout) + mean(d_train == d_holdout) / 2`` where
    both ``d_train`` and ``d_holdout`` are evaluated with the column ranges fitted on
    ``train`` only (Platzer & Reutterer 2021; ``mostlyai-qa`` ``calculate_dcr_share``).
    For equally sized independent training and holdout splits, an un-overfit generator
    scores near ``0.5``; values substantially above ``0.5`` indicate proximity toward
    training records relative to holdout records.

    Note:
        Direction: INFO (reference target ``<= 0.5`` for equally sized splits; values
        approaching ``1.0`` indicate memorisation of training records).
        Range: [0, 1].
        Caveat: Holdout DCR share is an empirical overfitting and similarity check,
        not a formal privacy guarantee (Yao et al. 2025, arXiv:2505.01524).

    Args:
        train: Real training records with shape ``(n_train, n_features)``.
        holdout: Real holdout records with shape ``(n_holdout, n_features)``.
        generated: Generated records with shape ``(n_generated, n_features)``.
        categorical: Optional boolean mask of shape ``(n_features,)`` marking
            categorical columns evaluated by exact match.
        chunk_size: Positive block size for 2D tiled search, or ``None`` for a single
            block.

    Returns:
        Scalar share in ``[0, 1]`` as a JAX array.

    Raises:
        TypeError: If ``chunk_size`` is not ``None`` and not a plain integer.
        ValueError: If inputs are not non-empty 2D matrices sharing ``n_features``,
            if ``train`` and ``holdout`` have unequal sample counts, or if
            ``categorical`` or ``chunk_size`` is invalid.
    """
    valid_chunk = check_batch_size(chunk_size)
    train_arr, holdout_arr, gen_arr = _promote_working_float(
        jnp.asarray(train), jnp.asarray(holdout), jnp.asarray(generated)
    )
    if (
        train_arr.ndim != _FEATURE_MATRIX_NDIM
        or holdout_arr.ndim != _FEATURE_MATRIX_NDIM
        or gen_arr.ndim != _FEATURE_MATRIX_NDIM
    ):
        msg = (
            "features must be 2-dimensional (samples, features), got "
            f"{train_arr.shape}, {holdout_arr.shape} and {gen_arr.shape}"
        )
        raise ValueError(msg)
    n_features = train_arr.shape[1]
    if holdout_arr.shape[1] != n_features or gen_arr.shape[1] != n_features:
        msg = (
            "train, holdout and generated features must share their feature dimension: "
            f"{n_features}, {holdout_arr.shape[1]}, {gen_arr.shape[1]}"
        )
        raise ValueError(msg)
    if n_features == 0:
        msg = "features must contain at least one column, got 0"
        raise ValueError(msg)
    if train_arr.shape[0] == 0 or holdout_arr.shape[0] == 0 or gen_arr.shape[0] == 0:
        msg = (
            "train, holdout and generated must each contain at least one sample, got "
            f"{train_arr.shape[0]}, {holdout_arr.shape[0]} and {gen_arr.shape[0]}"
        )
        raise ValueError(msg)
    if train_arr.shape[0] != holdout_arr.shape[0]:
        n_train, n_holdout = train_arr.shape[0], holdout_arr.shape[0]
        msg = (
            "dcr_share requires equal training and holdout sample counts for a calibrated "
            f"0.5 baseline (unequal splits shift the un-overfit expectation to "
            f"n_train / (n_train + n_holdout) = {n_train / (n_train + n_holdout):.3f}); "
            f"got train={n_train} and holdout={n_holdout}. Draw equal-size samples with "
            "a PRNG key before calling dcr_share."
        )
        raise ValueError(msg)
    cat_mask = _validate_categorical_mask(categorical, n_features)
    train_ranges = _column_ranges(train_arr)
    d_train, _ = _closest_record_search_with_ranges(
        train_arr, gen_arr, ranges=train_ranges, categorical=cat_mask, chunk_size=valid_chunk
    )
    d_holdout, _ = _closest_record_search_with_ranges(
        holdout_arr, gen_arr, ranges=train_ranges, categorical=cat_mask, chunk_size=valid_chunk
    )
    dtype = train_arr.dtype
    return jnp.mean((d_train < d_holdout).astype(dtype)) + jnp.asarray(0.5, dtype=dtype) * jnp.mean(
        (d_train == d_holdout).astype(dtype)
    )


def frechet_distance(
    mean_a: ArrayLike, cov_a: ArrayLike, mean_b: ArrayLike, cov_b: ArrayLike
) -> jax.Array:
    """Fréchet distance between two Gaussians given their means and covariances.

    ``|mu_a - mu_b|^2 + Tr(S_a + S_b - 2 (S_a^{1/2} S_b S_a^{1/2})^{1/2})``. The
    cross term is computed through the symmetric sandwich and the
    eigendecomposition-based :func:`substrax.math.matrix_sqrtm`, which
    stays on backends where ``jax.scipy.linalg.sqrtm`` has no kernel. This is the
    core of the Fréchet Inception Distance once features have been extracted.
    In float32 this form loses digits when the covariances are ill-conditioned;
    from feature matrices, :func:`frechet_feature_distance` avoids forming them.

    Note:
        Direction: LOWER (0.0 = identical Gaussians).
        Range: [0, inf).

    Args:
        mean_a: Mean of the first Gaussian with shape ``(d,)``.
        cov_a: Covariance of the first Gaussian with shape ``(d, d)``.
        mean_b: Mean of the second Gaussian with shape ``(d,)``.
        cov_b: Covariance of the second Gaussian with shape ``(d, d)``.

    Returns:
        Scalar distance as a JAX array, floored at zero.
    """

    def _symmetrize(matrix: jax.Array) -> jax.Array:
        return 0.5 * (matrix + matrix.T)

    cov_a = _symmetrize(jnp.asarray(cov_a, dtype=jnp.float32))
    cov_b = _symmetrize(jnp.asarray(cov_b, dtype=jnp.float32))
    diff = jnp.asarray(mean_a, dtype=jnp.float32) - jnp.asarray(mean_b, dtype=jnp.float32)
    highest = jax.lax.Precision.HIGHEST
    sqrt_cov_a = matrix_sqrtm(cov_a)
    sandwich = jnp.matmul(
        jnp.matmul(sqrt_cov_a, cov_b, precision=highest), sqrt_cov_a, precision=highest
    )
    cross = matrix_sqrtm(_symmetrize(sandwich))
    distance = jnp.sum(diff**2) + jnp.trace(cov_a) + jnp.trace(cov_b) - 2.0 * jnp.trace(cross)
    return jnp.maximum(distance, 0.0)


def frechet_feature_distance(real: ArrayLike, generated: ArrayLike) -> jax.Array:
    """Fréchet distance between the Gaussians fitted to two feature matrices.

    With Inception features this is the Fréchet Inception Distance; with any
    other extractor it is the same fidelity measure in that feature space.

    The covariances are never formed. With thin QR factors ``X - mean = Q R`` of
    each feature matrix, ``Tr(S) = ||R||_F^2 / (n - 1)``, and the cross term
    ``Tr((S_r S_g)^{1/2})`` is the sum of the singular values of ``R_r R_g^T``
    divided by ``sqrt((n_r - 1)(n_g - 1))``. Correlated features give covariances
    with condition numbers near 1e7, where float32 square roots of covariance
    matrices lose digits and differ between LAPACK builds; the factored form
    avoids squaring the condition number, though subtracting the cross term
    from the trace sum still amplifies rounding by
    ``(Tr(S_r) + Tr(S_g)) / distance`` when the two feature sets are close.

    Note:
        Direction: LOWER (0.0 = identical feature distributions).
        Range: [0, inf).

    Args:
        real: Real features with shape ``(n_real, n_features)``.
        generated: Generated features with shape ``(n_generated, n_features)``.

    Returns:
        Scalar distance as a JAX array.

    Raises:
        ValueError: If the feature matrices are not compatible, or either has fewer
            than two samples.
    """
    real_features, generated_features = _prepare_feature_arrays(real, generated)
    n_real, n_generated = real_features.shape[0], generated_features.shape[0]
    if min(n_real, n_generated) < _MIN_COVARIANCE_SAMPLES:
        msg = (
            "frechet_feature_distance needs at least two samples per side to estimate a "
            f"covariance, got {n_real} real and {n_generated} generated"
        )
        raise ValueError(msg)
    origin = jnp.mean(real_features, axis=0)
    real_shifted = real_features - origin
    generated_shifted = generated_features - origin
    real_mean = jnp.mean(real_shifted, axis=0)
    generated_mean = jnp.mean(generated_shifted, axis=0)
    # JAX's qr_jvp_rule leaves its internal matrix products at default precision;
    # scope highest precision around qr so reverse-mode gradients keep full precision on GPU.
    with jax.default_matmul_precision("highest"):
        real_factor = jnp.linalg.qr(real_shifted - real_mean, mode="r")
        generated_factor = jnp.linalg.qr(generated_shifted - generated_mean, mode="r")
    real_dof, generated_dof = n_real - 1, n_generated - 1
    cross = jnp.sum(
        jnp.linalg.svd(
            jnp.matmul(real_factor, generated_factor.T, precision=jax.lax.Precision.HIGHEST),
            compute_uv=False,
        )
    )
    distance = (
        jnp.sum((real_mean - generated_mean) ** 2)
        + jnp.sum(real_factor**2) / real_dof
        + jnp.sum(generated_factor**2) / generated_dof
        - 2.0 * cross / math.sqrt(real_dof * generated_dof)
    )
    return jnp.maximum(distance, 0.0)


def inception_score_per_split(probabilities: ArrayLike, *, splits: int = 10) -> jax.Array:
    """Inception score of each of ``splits`` equal chunks of class probabilities.

    Each chunk's score is ``exp(E_x KL(p(y|x) || p(y)))`` with ``p(y)`` the chunk's
    marginal; the spread across chunks is the score's usual error bar.

    Args:
        probabilities: Class probabilities with shape ``(n_samples, n_classes)``.
        splits: Number of equal chunks; rows beyond ``splits * (n // splits)`` are dropped.

    Returns:
        Per-chunk scores with shape ``(splits,)``.

    Raises:
        ValueError: If ``splits`` is not between 1 and the number of samples.
    """
    p = jnp.asarray(probabilities, dtype=jnp.float32)
    n_samples = p.shape[0]
    valid_splits = validate_positive_int(splits, "splits")
    if valid_splits > n_samples:
        msg = f"splits must be between 1 and the number of samples ({n_samples}), got {splits}"
        raise ValueError(msg)
    split_size = n_samples // valid_splits
    chunks = p[: valid_splits * split_size].reshape(valid_splits, split_size, -1)
    safe = jnp.maximum(chunks, _EPSILON)
    marginal = jnp.maximum(jnp.mean(chunks, axis=1, keepdims=True), _EPSILON)
    kl = jnp.sum(safe * (jnp.log(safe) - jnp.log(marginal)), axis=-1)
    return jnp.exp(jnp.mean(kl, axis=1))


def inception_score(probabilities: ArrayLike, *, splits: int = 10) -> jax.Array:  # noqa: DOC502  # raised by inception_score_per_split
    """Inception score: mean over ``splits`` chunks of ``exp(E KL(p(y|x) || p(y)))``.

    Note:
        Direction: HIGHER (up to the number of classes, reached by confident and
        evenly spread predictions).
        Range: [1, n_classes].

    Args:
        probabilities: Class probabilities with shape ``(n_samples, n_classes)``.
        splits: Number of equal chunks the score is averaged over.

    Returns:
        Scalar score as a JAX array.

    Raises:
        ValueError: If ``splits`` is not between 1 and the number of samples.
    """
    return jnp.mean(inception_score_per_split(probabilities, splits=splits))
