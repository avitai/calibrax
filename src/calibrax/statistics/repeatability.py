"""Experimental repeatability floor and Pearson-only Kramer ``R2_max`` ceiling.

Implements replicated paired-difference measurement-error estimation (ISO 5725;
Kramer et al., *J. Med. Chem.* 2012, 55:5165-5173; Landrum & Riniker,
*J. Chem. Inf. Model.* 2024, 64:1560-1567) to bound achievable predictive
correlation against replicate measurement noise.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Final

import numpy as np
from numpy.typing import ArrayLike


#: Minimum number of evaluation samples required before reporting Kramer ``R2_max``.
MIN_EVALUATION_SAMPLES: Final[int] = 20

#: Normal consistency factor ``sqrt(2) * Phi^{-1}(0.75)`` for MAD repeatability.
_MAD_PAIR_SCALE: Final[float] = math.sqrt(2.0) * 0.6744897501960817


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class RepeatabilitySummary:
    """Summary of replicate measurement noise and theoretical Pearson ceiling.

    Attributes:
        num_pairs: Number of replicate measurement pairs evaluated.
        sigma_rep_rms: Root-mean-square repeatability standard deviation
            ``sqrt(mean((y1 - y2)**2) / 2)``.
        sigma_rep_mad: Robust normal-consistent median-absolute-difference
            repeatability standard deviation ``median(|y1 - y2|) / (sqrt(2) * z_0.75)``.
        target_variance: Sample variance ``var(target_values, ddof=1)`` when
            ``target_values`` has at least 2 entries, else ``None``.
        kramer_r2_max: Pearson-only Kramer attenuation ceiling
            ``max(0, 1 - sigma_rep_rms**2 / target_variance)`` when
            ``len(target_values) >= min_evaluation_samples`` and
            ``target_variance > 0``, else ``None``.
    """

    num_pairs: int
    sigma_rep_rms: float
    sigma_rep_mad: float
    target_variance: float | None
    kramer_r2_max: float | None


def _validate_replicate_arrays(
    measurements_a: ArrayLike,
    measurements_b: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate that replicate inputs are finite, non-empty 1D arrays of equal length."""
    a = np.asarray(measurements_a, dtype=np.float64)
    b = np.asarray(measurements_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError(
            "measurements_a and measurements_b must be non-empty 1D arrays of equal length."
        )
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("measurements_a and measurements_b must contain only finite values.")
    return a, b


def _compute_target_stats(
    target_values: ArrayLike | None,
    *,
    sigma_rms: float,
    min_evaluation_samples: int,
) -> tuple[float | None, float | None]:
    """Compute sample target variance and Pearson Kramer ``R2_max`` when eligible."""
    if target_values is None:
        return None, None
    y = np.asarray(target_values, dtype=np.float64)
    if y.ndim != 1 or not np.all(np.isfinite(y)):
        raise ValueError("target_values must be a 1D finite array.")
    if y.size < 2:  # noqa: PLR2004
        return None, None
    target_var = float(np.var(y, ddof=1))
    if y.size < min_evaluation_samples or target_var <= 0.0:
        return target_var, None
    kramer_r2_max = float(max(0.0, 1.0 - (sigma_rms * sigma_rms) / target_var))
    return target_var, kramer_r2_max


def estimate_repeatability_floor(  # noqa: DOC502  # raised by _validate_replicate_arrays, _compute_target_stats
    measurements_a: ArrayLike,
    measurements_b: ArrayLike,
    *,
    target_values: ArrayLike | None = None,
    min_evaluation_samples: int = MIN_EVALUATION_SAMPLES,
) -> RepeatabilitySummary:
    """Estimate experimental repeatability ``sigma_rep`` and Pearson Kramer ``R2_max``.

    Args:
        measurements_a: First replicate measurement vector of shape ``(n_pairs,)``.
        measurements_b: Paired second replicate vector of shape ``(n_pairs,)``.
        target_values: Optional evaluation-set target vector on the same scale for
            computing ``kramer_r2_max`` (requires ``len >= min_evaluation_samples``).
        min_evaluation_samples: Minimum sample count required to emit
            ``kramer_r2_max`` (default ``20``).

    Returns:
        Immutable :class:`RepeatabilitySummary`.

    Raises:
        ValueError: If input arrays differ in shape, are empty, contain non-finite
            values, or if ``min_evaluation_samples < 2``.
    """
    if min_evaluation_samples < 2:  # noqa: PLR2004
        raise ValueError(
            f"min_evaluation_samples must be at least 2, got {min_evaluation_samples}."
        )
    a, b = _validate_replicate_arrays(measurements_a, measurements_b)
    diffs = a - b
    sigma_rms = float(np.sqrt(np.mean(diffs * diffs) / 2.0))
    sigma_mad = float(np.median(np.abs(diffs)) / _MAD_PAIR_SCALE)
    target_var, kramer_r2_max = _compute_target_stats(
        target_values,
        sigma_rms=sigma_rms,
        min_evaluation_samples=min_evaluation_samples,
    )
    return RepeatabilitySummary(
        num_pairs=int(a.size),
        sigma_rep_rms=sigma_rms,
        sigma_rep_mad=sigma_mad,
        target_variance=target_var,
        kramer_r2_max=kramer_r2_max,
    )


__all__ = [
    "MIN_EVALUATION_SAMPLES",
    "RepeatabilitySummary",
    "estimate_repeatability_floor",
]
