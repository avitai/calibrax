"""Pareto front identification for multi-objective benchmark analysis.

Identifies Pareto-optimal points for arbitrary ``M``-objective arrays and
two-metric benchmark ``Point`` collections, respecting ``MetricDef.direction``
for dominance checks and rejecting non-finite objective values.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from calibrax.core.models import is_higher_better, MetricDef, Point


_OBJECTIVE_MATRIX_NDIM = 2


def _validate_objective_matrix(
    objectives: ArrayLike,
    higher_is_better: Sequence[bool],
) -> np.ndarray:
    """Convert and validate a 2-D finite objective matrix for Pareto selection."""
    arr = np.asarray(objectives, dtype=np.float64)
    if arr.ndim != _OBJECTIVE_MATRIX_NDIM:
        msg = f"objectives must be a 2-D array, got shape {arr.shape}"
        raise ValueError(msg)
    if arr.shape[1] == 0:
        msg = "objectives must have at least one objective column"
        raise ValueError(msg)
    if len(higher_is_better) != arr.shape[1]:
        msg = (
            f"higher_is_better length ({len(higher_is_better)}) must match "
            f"number of objectives ({arr.shape[1]})"
        )
        raise ValueError(msg)
    if arr.shape[0] > 0 and not np.all(np.isfinite(arr)):
        msg = "objectives must contain only finite numeric values"
        raise ValueError(msg)
    return arr


def pareto_nondominated_indices(
    objectives: ArrayLike,
    *,
    higher_is_better: Sequence[bool],
) -> tuple[int, ...]:
    """Return sorted indices of non-dominated points for an ``M``-objective matrix.

    Point ``j`` dominates point ``i`` if ``j`` is at least as good as ``i`` in
    every objective and strictly better in at least one objective. Exact ties do
    not dominate one another. Inputs must be 2-D with at least one objective
    column, matching ``higher_is_better`` length, and strictly finite entries;
    otherwise a ``ValueError`` is raised during validation.

    Args:
        objectives: 2-D numeric array of shape ``(num_points, num_objectives)``.
        higher_is_better: Boolean sequence of length ``num_objectives`` giving
            the optimization direction of each objective column.

    Returns:
        Tuple of 0-based indices of Pareto-optimal points in ascending order.
    """
    arr = _validate_objective_matrix(objectives, higher_is_better)
    if arr.shape[0] == 0:
        return ()

    signs = np.where(np.asarray(higher_is_better, dtype=bool), 1.0, -1.0)
    oriented = arr * signs[np.newaxis, :]  # Maximize every column.

    at_least = np.all(oriented[:, np.newaxis, :] >= oriented[np.newaxis, :, :], axis=-1)
    strictly = np.any(oriented[:, np.newaxis, :] > oriented[np.newaxis, :, :], axis=-1)
    dominated_by_any = np.any(at_least & strictly, axis=0)
    return tuple(int(idx) for idx in np.flatnonzero(~dominated_by_any))


def _extract_finite_points(
    points: list[Point],
    x_metric: str,
    y_metric: str,
) -> tuple[list[int], list[tuple[float, float]]]:
    """Extract original indices and finite ``(x, y)`` pairs for points with both metrics."""
    indices: list[int] = []
    values: list[tuple[float, float]] = []
    for i, point in enumerate(points):
        if x_metric in point.metrics and y_metric in point.metrics:
            xv = float(point.metrics[x_metric].value)
            yv = float(point.metrics[y_metric].value)
            if math.isfinite(xv) and math.isfinite(yv):
                indices.append(i)
                values.append((xv, yv))
    return indices, values


def pareto_front(
    points: list[Point],
    x_metric: str,
    y_metric: str,
    *,
    metric_defs: dict[str, MetricDef] | None = None,
) -> list[Point]:
    """Identify Pareto-optimal points for two metrics.

    A point is Pareto-optimal if both metric values are present and finite and
    no other finite point is at least as good on both metrics and strictly
    better on at least one. Uses ``MetricDef.direction`` to determine "better".

    Args:
        points: List of benchmark points to analyze.
        x_metric: First metric name.
        y_metric: Second metric name.
        metric_defs: Optional metric definitions for direction. If not provided,
            defaults to higher-is-better for both metrics.

    Returns:
        List of Pareto-optimal points (subset of input, same order).
    """
    if not points:
        return []

    indices, values = _extract_finite_points(points, x_metric, y_metric)
    if not values:
        return []

    defs = metric_defs or {}
    x_higher = is_higher_better(defs.get(x_metric))
    y_higher = is_higher_better(defs.get(y_metric))

    front_positions = pareto_nondominated_indices(
        values,
        higher_is_better=(x_higher, y_higher),
    )
    return [points[indices[pos]] for pos in front_positions]
