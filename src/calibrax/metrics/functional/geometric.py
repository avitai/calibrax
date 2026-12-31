"""Geometric and point cloud metrics -- pure math.

Distance metrics for comparing point sets and shapes. All operations
are pure mathematical -- no pretrained models or external libraries.

Includes: chamfer_distance, earth_movers_distance, earth_movers_distance_1d,
directed_hausdorff, hausdorff_distance, rmsd, pairwise_rmsd.
Registered with ``domain="geometric"``.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from substrax.math import (
    as_bool_mask,
    pow2_divisor,
    sanitize_masked_nonfinite,
    scaled_norm,
)

from calibrax.metrics._utils import (
    _promote_working_float,
    safe_root,
    substitute_excluded,
)
from calibrax.metrics.functional._pairwise import scaled_lp_norm
from calibrax.metrics.functional.divergence import wasserstein_1d


_POINT_SET_NDIM = 2
# Order 2 is the squared Euclidean cost, computed without a square root.
_SQUARED_ORDER = 2.0
# Stepping the order by 8x per assignment keeps matched costs above float64 underflow.
_MATCH_ORDER_STEP = 8.0


def chamfer_distance(set_a: ArrayLike, set_b: ArrayLike) -> jax.Array:
    """Chamfer distance between two point sets.

    Mean of nearest-neighbor distances in both directions.
    Symmetric: CD(A, B) = CD(B, A).

    Args:
        set_a: First point set, shape (n, d).
        set_b: Second point set, shape (m, d).

    Returns:
        Chamfer distance. Lower is better. 0.0 = identical sets.

    Examples:
        >>> import jax.numpy as jnp
        >>> pts = jnp.array([[0.0, 0.0], [1.0, 1.0]])
        >>> chamfer_distance(pts, pts)
        0.0
    """
    a, b = _promote_working_float(jnp.asarray(set_a), jnp.asarray(set_b))

    # Pairwise distances (n, m)
    diff = a[:, None, :] - b[None, :, :]
    dists = scaled_norm(diff, axis=-1)

    # Mean of min distances in both directions
    mean_a_to_b = jnp.mean(jnp.min(dists, axis=1))
    mean_b_to_a = jnp.mean(jnp.min(dists, axis=0))

    return jnp.asarray(0.5, dtype=a.dtype) * (mean_a_to_b + mean_b_to_a)


def earth_movers_distance_1d(a: ArrayLike, b: ArrayLike) -> jax.Array:
    """1D Earth Mover's Distance (Wasserstein-1).

    Delegates to wasserstein_1d from the divergence module (DRY).

    Args:
        a: First 1D distribution/sample array.
        b: Second 1D distribution/sample array.

    Returns:
        EMD value. Lower is better. 0.0 = identical distributions.

    Examples:
        >>> import jax.numpy as jnp
        >>> earth_movers_distance_1d(jnp.array([1.0, 2.0, 3.0]), jnp.array([1.0, 2.0, 3.0]))
        0.0
    """
    return wasserstein_1d(a, b)


def _match_cost_matrix(dist: np.ndarray, p: float) -> np.ndarray:
    """Solve minimum-cost assignment for ``dist**p`` without underflowing matched distances.

    Starts from an assignment at ``min(p, 8)`` and raises the order by at most ``8x`` per step,
    rescaling by the largest *matched* distance of the previous step and capping unmatched ratios
    at ``(2 * count) ** (1 / order)``. Because the previous matching costs at most ``count`` after
    scaling by its largest distance, no pair capped at ``2 * count`` can enter the optimum, while
    the optimal matched cost stays bounded away from float64 underflow.
    """
    count = dist.shape[0]
    rows = np.arange(count)
    order = min(p, _MATCH_ORDER_STEP)
    max_dist = float(np.max(dist)) if dist.size > 0 else 0.0
    columns = linear_sum_assignment((dist / (max_dist or 1.0)) ** order)[1]
    while order < p:
        order = min(p, _MATCH_ORDER_STEP * order)
        largest = float(np.max(dist[rows, columns])) or 1.0
        ratio = np.minimum(dist / largest, (2.0 * count) ** (1.0 / order))
        columns = linear_sum_assignment(ratio**order)[1]
    return columns


def _optimal_matching(x: np.ndarray, y: np.ndarray, *, p: float) -> np.ndarray:
    """On the host: for each pair of point sets, the column matched to each row at minimum cost.

    The cost ``|x_i - y_j|^p`` is built in float64 and solved exactly by scipy's
    ``linear_sum_assignment`` (Crouse 2016). Leading dimensions are batch dimensions, broadcast
    between ``x`` and ``y`` as ``vmap_method="broadcast_all"`` may leave them. A pair with a
    non-finite cost gets the identity matching, so the device-side cost is non-finite too; the
    host never raises, as a ``pure_callback`` must not.
    """
    batch = np.broadcast_shapes(x.shape[:-2], y.shape[:-2])
    xs = np.broadcast_to(x, batch + x.shape[-2:]).reshape((-1, *x.shape[-2:]))
    ys = np.broadcast_to(y, batch + y.shape[-2:]).reshape((-1, *y.shape[-2:]))
    count = x.shape[-2]
    columns = np.empty((xs.shape[0], count), dtype=np.int32)
    for index, (x_set, y_set) in enumerate(zip(xs, ys, strict=True)):
        cost = cdist(x_set.astype(np.float64), y_set.astype(np.float64), "sqeuclidean")
        if not np.all(np.isfinite(cost)):
            columns[index] = np.arange(count)
        elif p == _SQUARED_ORDER:
            columns[index] = linear_sum_assignment(cost)[1]
        else:
            columns[index] = _match_cost_matrix(np.sqrt(cost), p)
    return columns.reshape((*batch, count))


def earth_movers_distance(x: ArrayLike, y: ArrayLike, *, p: float = 2.0) -> jax.Array:
    """Exact Earth Mover's Distance ``W_p`` between two equal-size, equally weighted point sets.

    ``W_p = (min_sigma mean_i |x_i - y_sigma(i)|^p)^(1/p)`` over permutations ``sigma``: for
    equal sizes and uniform weights an optimal transport plan is a permutation (Birkhoff), so the
    exact distance is a minimum-cost perfect matching. The matching is solved on the host by
    ``scipy.optimize.linear_sum_assignment`` through ``jax.pure_callback``, as scenic's Hungarian
    matcher does, from float64 costs. Its inputs pass through ``stop_gradient``, so the device
    gathers the matched points and recomputes the cost, and the gradient is that of the cost at
    the optimal matching (Danskin's theorem; OTT-JAX's ``ott.tools.unreg`` takes it the same
    way); forward and reverse mode both work. PointFlow (Yang et al. 2019) reports ``p = 1``.

    The callback needs a CPU device, so ``JAX_PLATFORMS`` must list ``cpu``. Under ``vmap`` the
    host receives the whole batch in one call. A non-finite point gives ``NaN``.

    Note:
        Direction: LOWER (0.0 = the sets are equal as multisets).
        Range: [0, inf).
        True metric between point sets of a fixed size. Symmetric.

    Args:
        x: First point set (n_points, n_features); a vector is one feature per point.
        y: Second point set with the same shape.
        p: The order, at least 1; static.

    Returns:
        ``W_p`` as a scalar, in the promoted floating dtype of ``x`` and ``y``.

    Raises:
        ValueError: If ``p`` is below 1 or not finite, or the two point sets differ in shape or
            are not one or two dimensional.
    """
    if not (math.isfinite(p) and p >= 1.0):
        msg = f"p must be finite and at least 1, got {p}"
        raise ValueError(msg)
    x_arr, y_arr = _promote_working_float(jnp.asarray(x), jnp.asarray(y))
    x_arr = x_arr[:, None] if x_arr.ndim == 1 else x_arr
    y_arr = y_arr[:, None] if y_arr.ndim == 1 else y_arr
    if x_arr.ndim != _POINT_SET_NDIM or x_arr.shape != y_arr.shape:
        msg = f"point sets must share one (n_points, n_features) shape, got {x_arr.shape} and {y_arr.shape}"
        raise ValueError(msg)
    if x_arr.shape[0] == 0:
        msg = "earth_movers_distance requires at least one sample in x and y"
        raise ValueError(msg)
    scale = pow2_divisor(jnp.maximum(jnp.max(jnp.abs(x_arr)), jnp.max(jnp.abs(y_arr))))
    x_scaled = x_arr / scale
    y_scaled = y_arr / scale
    columns = jax.pure_callback(
        functools.partial(_optimal_matching, p=p),
        jax.ShapeDtypeStruct(x_arr.shape[:1], jnp.int32),
        jax.lax.stop_gradient(x_scaled),
        jax.lax.stop_gradient(y_scaled),
        vmap_method="broadcast_all",
    )
    difference = x_scaled - y_scaled[columns]
    row_norms = scaled_norm(difference, axis=-1)
    return scaled_lp_norm(row_norms, order=p, mean=True) * scale


def directed_hausdorff(set_a: ArrayLike, set_b: ArrayLike) -> jax.Array:
    """Directed Hausdorff distance from set_a to set_b.

    max_{a in A} min_{b in B} d(a, b). NOT symmetric:
    directed_hausdorff(A, B) != directed_hausdorff(B, A) in general.

    Measures the worst-case nearest-neighbor distance from A to B.

    Args:
        set_a: Source point set, shape (n, d).
        set_b: Target point set, shape (m, d).

    Returns:
        Directed Hausdorff distance. Lower is better.

    Examples:
        >>> import jax.numpy as jnp
        >>> a = jnp.array([[0.0, 0.0], [1.0, 0.0]])
        >>> b = jnp.array([[0.0, 0.0]])
        >>> directed_hausdorff(a, b)  # 1.0 (point [1,0] is 1.0 from [0,0])
        ...
    """
    a, b = _promote_working_float(jnp.asarray(set_a), jnp.asarray(set_b))

    diff = a[:, None, :] - b[None, :, :]
    dists = scaled_norm(diff, axis=-1)

    # For each point in A, find min distance to B, then take max
    min_dists = jnp.min(dists, axis=1)
    return jnp.max(min_dists)


def hausdorff_distance(set_a: ArrayLike, set_b: ArrayLike) -> jax.Array:
    """Hausdorff distance (symmetric) between two point sets.

    max(directed_hausdorff(A, B), directed_hausdorff(B, A)).
    A true metric on non-empty compact subsets.

    Args:
        set_a: First point set, shape (n, d).
        set_b: Second point set, shape (m, d).

    Returns:
        Hausdorff distance. Lower is better. 0.0 = identical sets.

    Examples:
        >>> import jax.numpy as jnp
        >>> pts = jnp.array([[0.0, 0.0], [1.0, 1.0]])
        >>> hausdorff_distance(pts, pts)
        0.0
    """
    return jnp.maximum(
        directed_hausdorff(set_a, set_b),
        directed_hausdorff(set_b, set_a),
    )


def rmsd(
    coords_a: ArrayLike,
    coords_b: ArrayLike,
    *,
    mask_a: ArrayLike | None = None,
    mask_b: ArrayLike | None = None,
) -> jax.Array:
    """Root-mean-square deviation between two conformations after centring.

    Both conformations are translated to their centroid over the atoms present in
    both masks; no rotation is fitted, so this is the RMSD of pre-aligned
    structures.

    Note:
        Direction: LOWER (0.0 = identical conformations up to translation).
        Range: [0, inf); ``inf`` when the masks share no atom.

    Args:
        coords_a: Coordinates with shape ``(n_atoms, dims)``.
        coords_b: Coordinates with shape ``(n_atoms, dims)``.
        mask_a: Boolean presence mask with shape ``(n_atoms,)``; ``None`` keeps all.
        mask_b: Boolean presence mask with shape ``(n_atoms,)``; ``None`` keeps all.
            An atom absent from either mask contributes nothing even if its
            coordinates are ``NaN`` or infinite, which is what an absent atom's
            coordinates often are.

    Returns:
        Scalar deviation as a JAX array.
    """
    raw_a = coords_a if isinstance(coords_a, jax.Array) else jnp.asarray(coords_a)
    raw_b = coords_b if isinstance(coords_b, jax.Array) else jnp.asarray(coords_b)
    present_a = jnp.ones(raw_a.shape[0], dtype=bool) if mask_a is None else as_bool_mask(mask_a)
    present_b = jnp.ones(raw_b.shape[0], dtype=bool) if mask_b is None else as_bool_mask(mask_b)
    present_1d = present_a & present_b
    if mask_a is not None or mask_b is not None:
        # Neutralize excluded atoms in their original dtype before any dtype cast so
        # convert_element_type never touches absent-atom NaN/Inf under jax.debug_nans(True)
        # and finite masked outliers cannot overflow centroids or squared differences.
        present_col = present_1d[:, None]
        raw_a = substitute_excluded(raw_a, present_col)
        raw_b = substitute_excluded(raw_b, present_col)
    a, b = _promote_working_float(raw_a, raw_b)
    dtype = a.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    weights = present_1d.astype(dtype)[:, None]
    count = jnp.sum(weights)
    safe_count = jnp.where(count > zero, count, one)
    diff = (a - b) * weights
    mean_1 = jnp.sum(diff, axis=0, keepdims=True) / safe_count
    diff_1 = (diff - mean_1) * weights
    mean_2 = jnp.sum(diff_1, axis=0, keepdims=True) / safe_count
    centred = (diff_1 - mean_2) * weights
    rms = scaled_norm(centred) / safe_root(safe_count)
    return jnp.where(count > zero, rms, jnp.inf)


def pairwise_rmsd(coordinates: ArrayLike, mask: ArrayLike) -> jax.Array:
    """Symmetric matrix of :func:`rmsd` between every pair of conformations.

    Args:
        coordinates: Conformations with shape ``(n_conformations, n_atoms, dims)``.
        mask: Boolean presence masks with shape ``(n_conformations, n_atoms)``.

    Returns:
        Deviations with shape ``(n_conformations, n_conformations)`` and a zero diagonal.
    """
    raw_coords = coordinates if isinstance(coordinates, jax.Array) else jnp.asarray(coordinates)
    masks = as_bool_mask(mask)
    # Sanitize absent-atom non-finite entries in original dtype before casting so
    # convert_element_type never materializes masked NaN/Inf under jax.debug_nans(True).
    clean_coords = sanitize_masked_nonfinite(raw_coords, masks[..., None])
    (coords,) = _promote_working_float(clean_coords)

    def against_all(coords_i: ArrayLike, mask_i: ArrayLike) -> jax.Array:
        return jax.vmap(
            lambda coords_j, mask_j: rmsd(coords_i, coords_j, mask_a=mask_i, mask_b=mask_j)
        )(coords, masks)

    return jax.vmap(against_all)(coords, masks)
