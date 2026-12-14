"""Tests for calibrax.analysis.pareto module."""

from __future__ import annotations

import math

import numpy as np
import pytest

from calibrax.analysis import pareto_front, pareto_nondominated_indices
from calibrax.core.models import (
    Metric,
    MetricDef,
    MetricDirection,
    Point,
)


def _make_point(
    name: str, x_val: float, y_val: float, x_metric: str = "speed", y_metric: str = "accuracy"
) -> Point:
    """Helper to create a Point with two metrics."""
    return Point(
        name=name,
        scenario="s1",
        metrics={
            x_metric: Metric(value=x_val),
            y_metric: Metric(value=y_val),
        },
    )


class TestParetoFront:
    """Tests for pareto_front."""

    def test_single_point(self) -> None:
        """Single point is always on the front."""
        p = _make_point("a", 10.0, 20.0)
        front = pareto_front([p], "speed", "accuracy")
        assert len(front) == 1
        assert front[0] is p

    def test_dominated_point_excluded(self) -> None:
        """A dominated point should not be on the front."""
        dominant = _make_point("dominant", 10.0, 20.0)
        dominated = _make_point("dominated", 5.0, 10.0)
        front = pareto_front([dominant, dominated], "speed", "accuracy")
        assert len(front) == 1
        assert front[0].name == "dominant"

    def test_all_on_front(self) -> None:
        """Non-dominated points should all be on the front."""
        # Trade-off: a is fast but inaccurate, b is slow but accurate
        a = _make_point("a", 100.0, 10.0)
        b = _make_point("b", 10.0, 100.0)
        front = pareto_front([a, b], "speed", "accuracy")
        assert len(front) == 2

    def test_direction_aware_lower_is_better(self) -> None:
        """Lower-is-better direction should invert dominance."""
        defs = {
            "latency": MetricDef(name="latency", unit="ms", direction=MetricDirection.LOWER),
            "error": MetricDef(name="error", unit="", direction=MetricDirection.LOWER),
        }
        # Both lower is better: (1, 1) dominates (5, 5)
        good = Point(
            name="good",
            scenario="s1",
            metrics={
                "latency": Metric(value=1.0),
                "error": Metric(value=1.0),
            },
        )
        bad = Point(
            name="bad",
            scenario="s1",
            metrics={
                "latency": Metric(value=5.0),
                "error": Metric(value=5.0),
            },
        )
        front = pareto_front([good, bad], "latency", "error", metric_defs=defs)
        assert len(front) == 1
        assert front[0].name == "good"

    def test_missing_metrics_skipped(self) -> None:
        """Points missing either metric should be skipped."""
        complete = _make_point("complete", 10.0, 20.0)
        missing_x = Point(
            name="missing_x",
            scenario="s1",
            metrics={"accuracy": Metric(value=30.0)},
        )
        front = pareto_front([complete, missing_x], "speed", "accuracy")
        assert len(front) == 1
        assert front[0].name == "complete"

    def test_empty_list(self) -> None:
        """Empty input should return empty front."""
        assert pareto_front([], "speed", "accuracy") == []

    def test_three_points_mixed(self) -> None:
        """Mixed scenario with some dominated and some on front."""
        a = _make_point("a", 10.0, 80.0)  # On front
        b = _make_point("b", 80.0, 10.0)  # On front
        c = _make_point("c", 5.0, 5.0)  # Dominated by both
        front = pareto_front([a, b, c], "speed", "accuracy")
        assert len(front) == 2
        names = {p.name for p in front}
        assert names == {"a", "b"}

    def test_equal_on_one_metric(self) -> None:
        """Points equal on one metric, different on other."""
        a = _make_point("a", 10.0, 50.0)
        b = _make_point("b", 10.0, 40.0)
        # a dominates b: equal on speed, better on accuracy
        front = pareto_front([a, b], "speed", "accuracy")
        assert len(front) == 1
        assert front[0].name == "a"

    def test_order_preserved(self) -> None:
        """Front points should maintain input order."""
        a = _make_point("a", 100.0, 10.0)
        b = _make_point("b", 50.0, 50.0)
        c = _make_point("c", 10.0, 100.0)
        front = pareto_front([a, b, c], "speed", "accuracy")
        names = [p.name for p in front]
        assert names == ["a", "b", "c"]

    def test_nonfinite_metrics_excluded_from_front(self) -> None:
        """Points with NaN or Inf metric values must not leak onto the Pareto front."""
        good = _make_point("good", 10.0, 20.0)
        nan_x = _make_point("nan_x", math.nan, 100.0)
        nan_y = _make_point("nan_y", 100.0, math.nan)
        inf_x = _make_point("inf_x", math.inf, 20.0)
        neg_inf_y = _make_point("neg_inf_y", 10.0, -math.inf)

        front = pareto_front([good, nan_x, nan_y, inf_x, neg_inf_y], "speed", "accuracy")
        assert [p.name for p in front] == ["good"]

    def test_all_nonfinite_returns_empty(self) -> None:
        """When every point has a non-finite metric value, the front is empty."""
        pts = [_make_point("a", math.nan, 1.0), _make_point("b", 1.0, math.inf)]
        assert pareto_front(pts, "speed", "accuracy") == []


class TestParetoNondominatedIndices:
    """Tests for general-M pareto_nondominated_indices."""

    def test_three_objective_mixed_directions(self) -> None:
        """Identifies non-dominated skyline across three mixed-direction objectives."""
        objectives = np.array(
            [
                [0.9, 0.6, 0.05],  # front: highest obj0
                [0.5, 0.9, 0.02],  # front: highest obj1 & lowest obj2
                [0.4, 0.5, 0.20],  # dominated by both 0 and 1
                [0.9, 0.6, 0.05],  # exact tie with 0 -> also non-dominated
            ],
            dtype=np.float64,
        )
        front = pareto_nondominated_indices(objectives, higher_is_better=(True, True, False))
        assert front == (0, 1, 3)

    def test_empty_and_single_point(self) -> None:
        """Handles empty and single-row objective matrices."""
        assert (
            pareto_nondominated_indices(np.zeros((0, 3)), higher_is_better=(True, False, True))
            == ()
        )
        assert pareto_nondominated_indices(
            [[1.0, 2.0, 3.0]], higher_is_better=(True, True, True)
        ) == (0,)

    def test_single_objective(self) -> None:
        """Reduces to argmax/argmin ties for M = 1."""
        assert pareto_nondominated_indices(
            [[1.0], [3.0], [3.0], [2.0]], higher_is_better=(True,)
        ) == (
            1,
            2,
        )
        assert pareto_nondominated_indices([[1.0], [3.0], [1.0]], higher_is_better=(False,)) == (
            0,
            2,
        )

    def test_validation_rejects_bad_shape_length_and_nonfinite(self) -> None:
        """Rejects non-2D matrices, mismatched direction length, zero columns, and NaN/Inf."""
        with pytest.raises(ValueError, match="2-D"):
            pareto_nondominated_indices([1.0, 2.0], higher_is_better=(True,))
        with pytest.raises(ValueError, match="length"):
            pareto_nondominated_indices([[1.0, 2.0]], higher_is_better=(True,))
        with pytest.raises(ValueError, match="at least one"):
            pareto_nondominated_indices(np.zeros((2, 0)), higher_is_better=())
        with pytest.raises(ValueError, match="finite"):
            pareto_nondominated_indices(
                [[1.0, math.nan], [2.0, 1.0]], higher_is_better=(True, True)
            )
        with pytest.raises(ValueError, match="finite"):
            pareto_nondominated_indices(
                [[1.0, math.inf], [2.0, 1.0]], higher_is_better=(True, True)
            )
