"""Shared numerical and paired-test helpers for host-side statistical modules."""

from __future__ import annotations

import math
from typing import Literal, Protocol

import numpy as np
from jax.typing import ArrayLike
from numpy.typing import ArrayLike as HostArrayLike


class _LocationDistribution(Protocol):
    """Minimal frozen SciPy continuous distribution surface for p-values and CIs."""

    def cdf(self, x: float) -> float | np.floating: ...

    def sf(self, x: float) -> float | np.floating: ...

    def ppf(self, q: float) -> float | np.floating: ...


_MIN_SAMPLE_SIZE = 2
_FLOAT64_EPS = float(np.finfo(np.float64).eps)
_CONSTANT_SERIES_EPS_FACTOR = 10.0


def _higham_gamma(k: int, dtype: np.dtype[np.floating]) -> float:
    """Higham (2nd ed., Eq. 3.4) rounding constant ``k * u / (1 - k * u)`` for ``u = eps / 2``."""
    u = 0.5 * float(np.finfo(dtype).eps)
    ku = min(float(k) * u, 0.5)
    return ku / (1.0 - ku)


def _validate_paired_series(
    series_a: HostArrayLike | ArrayLike,
    series_b: HostArrayLike | ArrayLike,
    *,
    names: str,
    min_size_message: str,
    alpha: float,
    alternative: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate two 1-D paired finite series and shared hypothesis-test arguments."""
    a = np.asarray(series_a, dtype=np.float64)
    b = np.asarray(series_b, dtype=np.float64)
    if (a.ndim, b.ndim) != (1, 1) or a.shape != b.shape:
        msg = f"{names} must be 1-D arrays of identical shape, got {a.shape}, {b.shape}"
        raise ValueError(msg)
    if a.size < _MIN_SAMPLE_SIZE:
        raise ValueError(f"{min_size_message}, got {a.size}")
    if not np.all(np.isfinite(a) & np.isfinite(b)):
        raise ValueError(f"{names} must contain finite values")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"Unsupported alternative: {alternative!r}")
    return a, b


def _is_essentially_constant(stderr: float, mean_diff: float) -> bool:
    """Return True when dispersion lies at or below float64 constant-series rounding.

    Uses R's ``stats:::t.test.default`` rule (``stderr <= 10 * eps_64 * |mean_diff|``)
    in the ``float64`` working precision of the test arithmetic so ``float32`` inputs
    with real differentials are never collapsed to zero.
    """
    return stderr <= _CONSTANT_SERIES_EPS_FACTOR * _FLOAT64_EPS * abs(mean_diff)


def _location_test_p_and_ci(
    mean_diff: float,
    se: float,
    dist: _LocationDistribution,
    *,
    alpha: float,
    alternative: Literal["two-sided", "greater", "less"],
) -> tuple[float, float, float, float]:
    """Compute ``(statistic, p_value, ci_lower, ci_upper)`` from a frozen SciPy distribution."""
    if se == 0.0:
        stat = 0.0 if mean_diff == 0.0 else math.copysign(math.inf, mean_diff)
        if alternative == "two-sided":
            return stat, (1.0 if mean_diff == 0.0 else 0.0), mean_diff, mean_diff
        if alternative == "greater":
            return stat, (0.0 if mean_diff > 0.0 else 1.0), mean_diff, math.inf
        return stat, (0.0 if mean_diff < 0.0 else 1.0), -math.inf, mean_diff

    stat = mean_diff / se
    if alternative == "two-sided":
        p_val = float(2.0 * dist.sf(abs(stat)))
        half = float(dist.ppf(1.0 - alpha / 2.0)) * se
        return stat, p_val, mean_diff - half, mean_diff + half
    margin = float(dist.ppf(1.0 - alpha)) * se
    if alternative == "greater":
        return stat, float(dist.sf(stat)), mean_diff - margin, math.inf
    return stat, float(dist.cdf(stat)), -math.inf, mean_diff + margin
