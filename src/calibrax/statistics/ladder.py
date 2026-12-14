"""Matched-budget Baseline Ladder statistical comparison.

Composes :func:`calibrax.statistics.rm_tukey_hsd` and
:func:`calibrax.statistics.nadeau_bengio_t_test` with optional ROPE and
experimental repeatability context from :mod:`calibrax.statistics.repeatability`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from calibrax.statistics.nadeau_bengio import nadeau_bengio_t_test, NadeauBengioResult
from calibrax.statistics.repeatability import RepeatabilitySummary
from calibrax.statistics.tukey import RepeatedMeasuresTukeyResult, rm_tukey_hsd


@dataclass(frozen=True, slots=True, kw_only=True)
class LadderComparisonReport:
    """Statistical comparison across Baseline Ladder rungs on matched CV splits.

    Attributes:
        model_names: Ordered tuple of compared model or rung names.
        mean_scores: Mean CV score per model name.
        tukey_result: Repeated-measures Tukey HSD tiering across all models.
        pairwise_nadeau_bengio: Ordered ``(higher_rung, lower_rung)`` pairwise
            Nadeau-Bengio corrected t-test results.
        repeatability_summary: Optional replicate repeatability summary for
            ceiling context.
    """

    model_names: tuple[str, ...]
    mean_scores: dict[str, float]
    tukey_result: RepeatedMeasuresTukeyResult
    pairwise_nadeau_bengio: dict[tuple[str, str], NadeauBengioResult]
    repeatability_summary: RepeatabilitySummary | None = None


def _validate_cv_matrix(
    cv_scores_by_model: Mapping[str, ArrayLike],
) -> tuple[tuple[str, ...], np.ndarray]:
    """Validate at least two models with identical finite 1D fold-score lengths."""
    if len(cv_scores_by_model) < 2:  # noqa: PLR2004
        raise ValueError("cv_scores_by_model must contain at least 2 models to compare.")
    names = tuple(cv_scores_by_model.keys())
    cols: list[np.ndarray] = []
    expected_len: int | None = None
    for name in names:
        arr = np.asarray(cv_scores_by_model[name], dtype=np.float64)
        if arr.ndim != 1 or arr.size < 2 or not np.all(np.isfinite(arr)):  # noqa: PLR2004
            raise ValueError(f"Model {name!r} scores must be a finite 1D array with >= 2 folds.")
        if expected_len is None:
            expected_len = int(arr.size)
        elif int(arr.size) != expected_len:
            raise ValueError(
                f"Model {name!r} has {arr.size} folds, expected {expected_len} to match."
            )
        cols.append(arr)
    return names, np.stack(cols, axis=1)


def evaluate_baseline_ladder(  # noqa: DOC502  # raised by _validate_cv_matrix
    cv_scores_by_model: Mapping[str, ArrayLike],
    *,
    test_fraction: float | None = None,
    n_folds: int | None = None,
    higher_is_better: bool = True,
    alpha: float = 0.05,
    rope: float = 0.0,
    repeatability_summary: RepeatabilitySummary | None = None,
) -> LadderComparisonReport:
    """Compare Baseline Ladder rungs using repeated-measures Tukey HSD and Nadeau-Bengio.

    Args:
        cv_scores_by_model: Ordered mapping from rung/model name to 1D CV split
            scores (identical split order across models).
        test_fraction: Optional held-out fraction per CV split for Nadeau-Bengio
            variance correction (mutually exclusive with ``n_folds``).
        n_folds: Optional fold count ``K`` for Nadeau-Bengio variance correction.
        higher_is_better: Whether larger metric values are better (default ``True``).
        alpha: Family-wise / pairwise significance level (default ``0.05``).
        rope: Practical equivalence half-width (Region of Practical Equivalence).
        repeatability_summary: Optional repeatability summary for ceiling context.

    Returns:
        :class:`LadderComparisonReport` containing Tukey HSD tiers and all ordered
        higher-vs-lower pairwise Nadeau-Bengio tests.

    Raises:
        ValueError: If fewer than two models are given, fold arrays differ in length
            or contain non-finite values, or Tukey/Nadeau-Bengio parameters are invalid.
    """
    names, matrix = _validate_cv_matrix(cv_scores_by_model)
    tukey = rm_tukey_hsd(
        matrix,
        model_names=names,
        alpha=alpha,
        higher_is_better=higher_is_better,
        rope=rope,
    )
    pairwise: dict[tuple[str, str], NadeauBengioResult] = {}
    for hi_idx in range(1, len(names)):
        for lo_idx in range(hi_idx):
            pairwise[(names[hi_idx], names[lo_idx])] = nadeau_bengio_t_test(
                matrix[:, hi_idx],
                matrix[:, lo_idx],
                test_fraction=test_fraction,
                n_folds=n_folds,
                alpha=alpha,
                rope=rope,
            )
    means = {name: float(np.mean(matrix[:, idx])) for idx, name in enumerate(names)}
    return LadderComparisonReport(
        model_names=names,
        mean_scores=means,
        tukey_result=tukey,
        pairwise_nadeau_bengio=pairwise,
        repeatability_summary=repeatability_summary,
    )


__all__ = [
    "LadderComparisonReport",
    "evaluate_baseline_ladder",
]
