"""Distance functions across geometric spaces.

Pure functions for computing distances between vectors or distributions.
Covers the three constant-curvature geometries: Euclidean (zero curvature),
cosine/spherical (positive curvature), and Poincare/Lorentz/hyperbolic
(negative curvature). Also includes discrete set distances (Hamming, Jaccard)
and the Randers asymmetric Finsler distance for directed relationships.

Includes 11 functions: cosine_distance, euclidean_distance, manhattan_distance,
chebyshev_distance, mahalanobis_distance, hamming_distance, minkowski_distance,
jaccard_distance, poincare_distance, lorentz_distance, randers_distance.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from substrax.math import scaled_norm
from substrax.solver import nan_when_false

from calibrax.metrics._utils import (
    _MIN_NORM,
    _prepare_arrays,
    _promote_working_float,
    floor_at,
    pow2_divisor,
    safe_asinh,
    safe_divide,
    safe_norm,
    safe_root,
)
from calibrax.metrics.functional._hyperboloid import hyperboloid_haversine_distance


def _batch_or_single(  # noqa: DOC502  # raised by _prepare_arrays
    a: ArrayLike,
    b: ArrayLike,
    fn: Callable[..., jax.Array],
    **kwargs: ArrayLike | None,
) -> jax.Array:
    """Apply a distance function to 1D or 2D inputs.

    For 1D: compute single distance.
    For 2D: compute per-row distance, return mean.

    The dispatch reads ``a.ndim``, so the two inputs must already agree: ``(n, 1)`` against
    ``(n,)`` would take the batched branch and pair each row of one with a scalar of the
    other, returning the mean of a comparison between a vector and a number. A distance is
    between two points of the same space, so the pair is refused here rather than answered.

    Args:
        a: First array (1D or 2D).
        b: Second array (1D or 2D), the same shape as ``a``.
        fn: Distance function accepting two 1D arrays.
        **kwargs: Additional keyword arguments for fn.

    Returns:
        Distance as a scalar value.

    Raises:
        ValueError: If ``a`` and ``b`` do not have the same shape.
    """
    a, b = _prepare_arrays(a, b)
    if a.ndim == 1:
        return fn(a, b, **kwargs)
    # 2D: vmap over axis 0, then mean
    batched_fn = jax.vmap(lambda x, y: fn(x, y, **kwargs))
    return jnp.mean(batched_fn(a, b))


def cosine_distance(a: ArrayLike, b: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Cosine distance: ``1 - cosine_similarity(a, b)``.

    Measures angular separation between vectors. Lives on the
    unit sphere (positive curvature geometry).

    Note:
        Direction: LOWER (0.0 = identical direction).
        Range: [0, 2]. 0 = same direction, 1 = orthogonal, 2 = opposite.
        Returns ``NaN`` with exact zero gradient when either vector has zero
        norm (previously ``1.0``).
        Not a true metric (violates triangle inequality), but
        ``arccos(1 - d)`` is a true metric on the sphere.
        Invariant under scaling.

    Args:
        a: First vector or batch of vectors.
        b: Second vector or batch of vectors.

    Returns:
        Cosine distance as a scalar value.

    Examples:
        >>> import jax.numpy as jnp
        >>> cosine_distance(jnp.array([1.0, 0.0]), jnp.array([1.0, 0.0]))
        0.0

    Raises:
        ValueError: If ``a`` and ``b`` do not have the same shape.
    """

    def _single(x: jax.Array, y: jax.Array) -> jax.Array:
        xf, yf = _promote_working_float(x, y)
        dtype = xf.dtype
        zero = dtype.type(0.0)
        one = dtype.type(1.0)
        half = dtype.type(0.5)
        dx = pow2_divisor(jnp.max(jnp.abs(xf)))
        dy = pow2_divisor(jnp.max(jnp.abs(yf)))
        xs = xf * (one / dx)
        ys = yf * (one / dy)
        nx = safe_norm(xs)
        ny = safe_norm(ys)
        valid = (nx != zero) & (ny != zero)
        x_hat = xs / jnp.where(valid, nx, one)
        y_hat = ys / jnp.where(valid, ny, one)
        # 1 - cos(theta) = 0.5 * ||x_hat - y_hat||_2^2 avoids catastrophic
        # cancellation near theta = 0 while remaining exact over [0, pi].
        return nan_when_false(valid, half * jnp.sum(jnp.square(x_hat - y_hat)))

    return _batch_or_single(a, b, _single)


def euclidean_distance(a: ArrayLike, b: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Euclidean (L2) distance.

    Standard distance in flat (zero curvature) Euclidean space.

    Note:
        Direction: LOWER (0.0 = identical).
        Range: [0, inf).
        True metric: satisfies identity, symmetry, triangle inequality.
        Invariant under rotation and translation.

    Args:
        a: First vector or batch of vectors.
        b: Second vector or batch of vectors.

    Returns:
        Euclidean distance as a scalar value.

    Examples:
        >>> import jax.numpy as jnp
        >>> euclidean_distance(jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0]))
        1.4142...

    Raises:
        ValueError: If ``a`` and ``b`` do not have the same shape.
    """

    def _single(x: jax.Array, y: jax.Array) -> jax.Array:
        return scaled_norm(x - y)

    return _batch_or_single(a, b, _single)


def manhattan_distance(a: ArrayLike, b: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Manhattan (L1) distance.

    Sum of absolute differences. Also called taxicab or city-block distance.

    Note:
        Direction: LOWER (0.0 = identical).
        Range: [0, inf).
        True metric. Invariant under translation.

    Args:
        a: First vector or batch of vectors.
        b: Second vector or batch of vectors.

    Returns:
        Manhattan distance as a scalar value.

    Examples:
        >>> import jax.numpy as jnp
        >>> manhattan_distance(jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0]))
        2.0

    Raises:
        ValueError: If ``a`` and ``b`` do not have the same shape.
    """

    def _single(x: jax.Array, y: jax.Array) -> jax.Array:
        return jnp.sum(jnp.abs(x - y))

    return _batch_or_single(a, b, _single)


def chebyshev_distance(a: ArrayLike, b: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Chebyshev (L-infinity) distance.

    Maximum absolute difference across dimensions.

    Note:
        Direction: LOWER (0.0 = identical).
        Range: [0, inf).
        True metric. Invariant under translation.

    Args:
        a: First vector or batch of vectors.
        b: Second vector or batch of vectors.

    Returns:
        Chebyshev distance as a scalar value.

    Examples:
        >>> import jax.numpy as jnp
        >>> chebyshev_distance(jnp.array([1.0, 0.0]), jnp.array([0.0, 3.0]))
        3.0

    Raises:
        ValueError: If ``a`` and ``b`` do not have the same shape.
    """

    def _single(x: jax.Array, y: jax.Array) -> jax.Array:
        return jnp.max(jnp.abs(x - y))

    return _batch_or_single(a, b, _single)


def mahalanobis_distance(  # noqa: DOC502  # raised by _prepare_arrays
    a: ArrayLike,
    b: ArrayLike,
    *,
    precision_matrix: ArrayLike | None = None,
) -> jax.Array:
    """Mahalanobis distance.

    Generalized Euclidean distance weighted by an inverse covariance
    (precision) matrix: ``sqrt((a-b)^T S^-1 (a-b))``.

    Note:
        Direction: LOWER (0.0 = identical).
        Range: [0, inf), or ``NaN`` -- see ``precision_matrix``.
        True metric when precision_matrix is positive definite.
        Reduces to Euclidean when precision_matrix is identity.

    Args:
        a: First vector or batch of vectors.
        b: Second vector or batch of vectors.
        precision_matrix: Inverse covariance matrix. If None, uses identity
            (equivalent to Euclidean distance). It must be positive semi-definite:
            ``(a-b)^T S^-1 (a-b)`` is negative for some pair when it is not, and the
            root of a negative is ``NaN``. That matches
            ``scipy.spatial.distance.mahalanobis`` and
            ``sklearn.metrics.pairwise_distances(metric="mahalanobis")``, both measured
            to return ``NaN`` for an indefinite matrix. A positive semi-definite matrix
            never reaches it: identical points give exactly zero and near-identical
            points a small positive value, measured over 200 trials per case.

    Returns:
        Mahalanobis distance as a scalar value.

    Examples:
        >>> import jax.numpy as jnp
        >>> a = jnp.array([1.0, 0.0])
        >>> b = jnp.array([0.0, 1.0])
        >>> mahalanobis_distance(a, b)  # identity → Euclidean
        1.4142...

    Raises:
        ValueError: If ``a`` and ``b`` do not have the same shape.
    """

    def _single(x: jax.Array, y: jax.Array, *, prec: jax.Array | None = None) -> jax.Array:
        diff = x - y
        if prec is None:
            return scaled_norm(diff)
        d_scale = pow2_divisor(jnp.max(jnp.abs(diff)))
        p_scale = pow2_divisor(jnp.max(jnp.abs(prec)))
        d_unit = diff / d_scale
        p_unit = prec / p_scale
        quad = jnp.dot(
            d_unit,
            jnp.dot(p_unit, d_unit, precision=jax.lax.Precision.HIGHEST),
            precision=jax.lax.Precision.HIGHEST,
        )
        return safe_root(quad) * (d_scale * safe_root(p_scale))

    # The shared helper, rather than a second copy of its dispatch: it takes the keyword
    # through, and with it comes the shape check every other distance here gets.
    prec_arr = None if precision_matrix is None else jnp.asarray(precision_matrix)
    return _batch_or_single(a, b, _single, prec=prec_arr)


def hamming_distance(a: ArrayLike, b: ArrayLike) -> jax.Array:
    """Hamming distance: fraction of differing positions.

    Discrete metric on integer or boolean arrays.

    Note:
        Direction: LOWER (0.0 = identical).
        Range: [0, 1].
        True metric on discrete space.

    Args:
        a: First integer/boolean array.
        b: Second integer/boolean array.

    Returns:
        Hamming distance as a scalar value.

    Examples:
        >>> import jax.numpy as jnp
        >>> hamming_distance(jnp.array([1, 0, 1]), jnp.array([1, 1, 1]))
        0.333...
    """
    a_arr = jnp.asarray(a).ravel()
    b_arr = jnp.asarray(b).ravel()
    return jnp.mean(a_arr != b_arr)


def minkowski_distance(a: ArrayLike, b: ArrayLike, *, p: float = 2.0) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Minkowski (Lp) distance.

    Generalized distance: ``(sum|a_i - b_i|^p)^(1/p)``.
    p=1 is Manhattan, p=2 is Euclidean.

    Note:
        Direction: LOWER (0.0 = identical).
        Range: [0, inf).
        True metric for p >= 1.

    Args:
        a: First vector or batch of vectors.
        b: Second vector or batch of vectors.
        p: Order of the norm. Must be >= 1.

    Returns:
        Minkowski distance as a scalar value.

    Examples:
        >>> import jax.numpy as jnp
        >>> minkowski_distance(jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0]), p=1.0)
        2.0

    Raises:
        ValueError: If ``a`` and ``b`` do not have the same shape.
    """

    def _single(x: jax.Array, y: jax.Array, *, p: float = 2.0) -> jax.Array:
        diff = x - y
        if p == 2.0:  # noqa: PLR2004
            return scaled_norm(diff)
        scale = pow2_divisor(jnp.max(jnp.abs(diff)))
        return safe_root(jnp.sum((jnp.abs(diff) / scale) ** p), order=p) * scale

    return _batch_or_single(a, b, _single, p=p)


def jaccard_distance(a: ArrayLike, b: ArrayLike) -> jax.Array:
    """Jaccard distance: ``1 - |A intersection B| / |A union B|``.

    Set-based distance for binary vectors. Complement of the
    Jaccard similarity index.

    Note:
        Direction: LOWER (0.0 = identical sets).
        Range: [0, 1].
        True metric on the space of finite sets.
        Symmetric: ``J(A,B) = J(B,A)``.

    Args:
        a: First binary/non-negative vector.
        b: Second binary/non-negative vector.

    Returns:
        Jaccard distance as a scalar value.

    Examples:
        >>> import jax.numpy as jnp
        >>> jaccard_distance(jnp.array([1, 1, 0]), jnp.array([1, 0, 1]))
        0.666...
    """
    a_arr = jnp.asarray(a).ravel().astype(jnp.float32)
    b_arr = jnp.asarray(b).ravel().astype(jnp.float32)
    intersection = jnp.sum(jnp.minimum(a_arr, b_arr))
    union = jnp.sum(jnp.maximum(a_arr, b_arr))
    return 1.0 - safe_divide(intersection, union)


def poincare_distance(  # noqa: DOC502  # raised by _prepare_arrays
    a: ArrayLike,
    b: ArrayLike,
    *,
    curvature: float = 1.0,
) -> jax.Array:
    """Geodesic distance in the Poincare ball model of hyperbolic space.

    Points must lie inside the ball: ``curvature * ||x||^2 < 1``.
    Hyperbolic space has exponential volume growth matching tree/hierarchy
    structures.

    ``d(x, y) = 2 asinh(sqrt(t)) / sqrt(c)`` with ``t = c ||x - y||^2 / ((1 - c ||x||^2)
    (1 - c ||y||^2))``, the half-angle form of ``arccosh(1 + 2t) / sqrt(c)``, as hyperbolix computes
    it (:func:`_poincare_ball_distance`): identical points are exactly 0 with a zero gradient, a
    close pair keeps its float32 digits, and a far pair has no ``atanh`` domain clip to reach. A
    point on or outside the ball, which is no point of the model, meets hyperbolix's floor on
    ``1 - c ||x||^2`` and gives a large finite distance (about 13.3 from the origin at
    ``c = 1`` in float32).

    Note:
        Direction: LOWER (0.0 = identical points).
        Range: [0, inf).
        True metric. Symmetric. Differentiable.
        Distance grows without bound as points approach the ball boundary.
        Complements cosine_distance (spherical/positive curvature)
        and euclidean_distance (flat/zero curvature).

    Args:
        a: First point or batch inside the Poincare ball.
        b: Second point or batch inside the Poincare ball.
        curvature: Curvature parameter (default 1.0). Higher values
            shrink the ball radius.

    Returns:
        Poincare distance as a scalar value.

    Examples:
        >>> import jax.numpy as jnp
        >>> poincare_distance(jnp.array([0.0, 0.0]), jnp.array([0.5, 0.0]))
        1.0986...

    Raises:
        ValueError: If ``a`` and ``b`` do not have the same shape.
    """
    return _batch_or_single(a, b, _poincare_ball_distance, curvature=curvature)


def _ball_divisor_floor(c: ArrayLike, dtype: jnp.dtype) -> jax.Array:
    """The floor on a ``1 - c ||x||^2`` that divides, hyperbolix's ``_boundary_divisor_floor``.

    Half of ``1 - c m^2`` at hyperbolix's projection cap ``m = 1 / sqrt(c) - eps^0.75``, that is
    ``sqrt(c) eps^0.75 - c eps^1.5 / 2``: below the rounding band of any point inside the ball,
    so it binds only for a point on or outside it, whose divisor it keeps positive.

    Args:
        c: The curvature.
        dtype: The points' floating dtype.

    Returns:
        The floor.
    """
    eps_power = float(jnp.finfo(dtype).eps) ** 0.75
    abs_c = jnp.abs(jnp.asarray(c, dtype=dtype))
    sqrt_abs_c = jnp.sqrt(floor_at(abs_c, _MIN_NORM))
    return 0.5 * (2.0 * sqrt_abs_c * eps_power - abs_c * eps_power**2)


def _poincare_ball_distance(x: jax.Array, y: jax.Array, *, curvature: ArrayLike) -> jax.Array:
    """The geodesic distance between two points of the Poincare ball, free of cancellation.

    Ported from hyperbolix, ``hyperbolix/manifolds/poincare.py`` ``_dist_mobius_direct`` and
    ``hyperbolix/manifolds/_gyrovector_core.py`` ``_boundary_divisor_floor`` at commit
    96aba0558e0b41e88a98b6670fa28928431720a7 (MIT License, Copyright (c) 2026 Timo Klein, Thomas
    Lang; the notice is in :mod:`calibrax.metrics._utils`).

    ``arccosh(1 + 2t)`` puts the whole separation of a close pair into a perturbation of a leading
    1, which float32 rounds away (a pair 1e-5 apart read 0), and its derivative is infinite at 1,
    so ``d(x, x)`` had a NaN gradient. The identity ``arccosh(1 + 2t) = 2 asinh(sqrt(t))`` has no
    leading 1, ``asinh``'s derivative is at most 1, and ``safe_root`` gives the separation an
    exact 0 with a zero gradient. ``2 atanh(||(-x) (+) y||)`` (geoopt, HypLL) is the same function
    but saturates at ``atanh``'s float32 domain clip for a far pair: hyperbolix measured 14.333,
    with a zero gradient, for pairs 14.4 and 18.0 apart.

    Args:
        x: A point of the ball.
        y: Another.
        curvature: ``c > 0``; the ball has radius ``1 / sqrt(c)``.

    Returns:
        The distance.
    """
    c = jnp.asarray(curvature, dtype=x.dtype)
    sqrt_c = jnp.sqrt(c)
    separation = safe_root(jnp.sum((y - x) ** 2))
    floor = _ball_divisor_floor(c, x.dtype)
    gap_x = floor_at(1.0 - c * jnp.sum(x**2), floor)
    gap_y = floor_at(1.0 - c * jnp.sum(y**2), floor)
    sqrt_t = sqrt_c * separation / jnp.sqrt(gap_x * gap_y)
    return 2.0 * safe_asinh(sqrt_t) / sqrt_c


def lorentz_distance(a: ArrayLike, b: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Geodesic distance on the Lorentz (hyperboloid) model of hyperbolic space.

    Points live on the upper hyperboloid ``<x,x>_L = -1, x_0 > 0`` in R^(n+1).
    Uses the Minkowski inner product: ``<a,b>_L = -a_0*b_0 + sum(a_i*b_i)``.
    Isometric to the Poincare ball but numerically more stable near
    the boundary.

    Note:
        Direction: LOWER (0.0 = identical points).
        Range: [0, inf).
        True metric. Symmetric. Differentiable.
        Invariant under Lorentz transformations.
        More numerically stable than Poincare for optimization.

    Args:
        a: First point on the hyperboloid (first component is time-like).
        b: Second point on the hyperboloid.

    Returns:
        Lorentz distance as a scalar value.

    Examples:
        >>> import jax.numpy as jnp
        >>> # Point on hyperboloid: x_0 = sqrt(1 + ||x||^2)
        >>> a = jnp.array([1.0, 0.0, 0.0])  # origin on hyperboloid
        >>> lorentz_distance(a, a)
        0.0

    Raises:
        ValueError: If ``a`` and ``b`` do not have the same shape.
    """
    return _batch_or_single(a, b, hyperboloid_haversine_distance)


def randers_distance(
    a: ArrayLike, b: ArrayLike, *, direction: ArrayLike, magnitude: float
) -> jax.Array:
    """Randers distance: an asymmetric Finsler metric with a drift ``magnitude * u``.

    ``d_R(a, b) = ||b - a||_2 + magnitude * <u, b - a>`` with ``u = direction / ||direction||``
    (Randers 1941). The drift's norm is ``magnitude``, and ``magnitude < 1`` keeps the
    distance positive, so the constraint is a Python float checked when the metric is called,
    as Finsler MDS does (Dages et al. 2025); the direction may be traced, and a zero direction
    gives the Euclidean distance. Batches of points give the mean distance over the pairs.

    Note:
        Direction: LOWER (0.0 = identical points).
        Range: [0, inf).
        NOT a true metric (asymmetric: ``d(a,b) != d(b,a)``).
        The asymmetry is a geometric feature, not a deficiency.
        Applications: directed graph embeddings, latent space geometry.

    Args:
        a: First point or batch of points.
        b: Second point or batch of points.
        direction: The drift's direction; only its direction is used.
        magnitude: The drift's norm, a Python float in ``[0, 1)``. Static under ``jax.jit``
            (``static_argnames=("magnitude",)``).

    Returns:
        Randers distance as a scalar value.

    Raises:
        TypeError: If ``magnitude`` is not a Python number.
        ValueError: If ``magnitude`` is outside ``[0, 1)``.

    Examples:
        >>> import jax.numpy as jnp
        >>> a = jnp.array([0.0, 0.0])
        >>> b = jnp.array([1.0, 0.0])
        >>> randers_distance(a, b, direction=jnp.array([1.0, 0.0]), magnitude=0.5)
        1.5
    """
    if isinstance(magnitude, bool) or not isinstance(magnitude, int | float):
        msg = f"magnitude must be a Python float in [0, 1), got {type(magnitude).__name__}"
        raise TypeError(msg)
    if not 0.0 <= magnitude < 1.0:
        msg = f"magnitude must lie in [0, 1) for a positive Randers distance, got {magnitude}"
        raise ValueError(msg)
    direction_arr = jnp.asarray(direction)
    norm = scaled_norm(direction_arr)
    has_direction = norm > 0.0
    unit = jnp.where(has_direction, direction_arr / jnp.where(has_direction, norm, 1.0), 0.0)
    drift = magnitude * unit

    def _single(x: jax.Array, y: jax.Array) -> jax.Array:
        diff = y - x
        return scaled_norm(diff) + jnp.dot(drift, diff, precision=jax.lax.Precision.HIGHEST)

    return _batch_or_single(a, b, _single)
