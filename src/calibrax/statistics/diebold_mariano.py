"""Diebold-Mariano equal predictive accuracy test with HLN small-sample correction.

Implements the Diebold and Mariano (*JBES* 1995) forecast-comparison test for
serially correlated ``h``-step-ahead loss differentials with the Harvey, Leybourne,
and Newbold (*IJF* 1997, Eqs. 3, 5, 9) finite-sample variance correction and
Student-``t_{T-1}`` reference distribution, plus an optional Newey-West (*Econometrica*
1987) Bartlett-weighted positive semi-definite long-run variance estimator.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from jax.typing import ArrayLike
from numpy.typing import ArrayLike as HostArrayLike
from scipy.stats import norm, t as student_t
from substrax.records import read_record
from substrax.typing import JsonValue
from substrax.validation import validate_positive_int

from calibrax.statistics._numerics import (
    _is_essentially_constant,
    _location_test_p_and_ci,
    _validate_paired_series,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class DieboldMarianoResult:
    """Result of a Diebold-Mariano equal predictive accuracy test.

    Attributes:
        statistic: Test statistic ``mean_diff / se`` (after HLN scaling when enabled),
            or ``NaN`` when the rectangular long-run variance estimate is non-positive.
        p_value: p-value under Student-``t_{T-1}`` (when ``hln_correction=True``) or
            the standard normal distribution, or ``NaN`` when ``statistic`` is ``NaN``.
        mean_diff: Sample mean of loss differentials ``mean(losses_a - losses_b)``.
            Negative values favor forecast A; positive values favor forecast B.
        se: Long-run standard error of ``mean_diff`` (divided by the HLN multiplier
            when ``hln_correction=True``), or ``NaN`` when the variance estimate is
            non-positive.
        df: Student-``t`` degrees of freedom ``T - 1`` when ``hln_correction=True``,
            else ``None`` for the asymptotic normal test.
        horizon: Forecast horizon ``h >= 1`` (autocovariances included through lag
            ``h - 1``).
        ci_lower: Lower ``(1 - alpha)`` confidence bound on ``mean_diff``.
        ci_upper: Upper ``(1 - alpha)`` confidence bound on ``mean_diff``.
        significant: Whether ``p_value < alpha`` (``False`` when ``p_value`` is ``NaN``).
    """

    statistic: float
    p_value: float
    mean_diff: float
    se: float
    df: int | None
    horizon: int
    ci_lower: float
    ci_upper: float
    significant: bool

    def to_dict(self) -> dict[str, JsonValue]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "statistic": float(self.statistic),
            "p_value": float(self.p_value),
            "mean_diff": float(self.mean_diff),
            "se": float(self.se),
            "df": None if self.df is None else int(self.df),
            "horizon": int(self.horizon),
            "ci_lower": float(self.ci_lower),
            "ci_upper": float(self.ci_upper),
            "significant": self.significant,
        }

    @classmethod
    def from_dict(  # noqa: DOC502  # raised by read_record
        cls, data: Mapping[str, JsonValue]
    ) -> DieboldMarianoResult:
        """Read the record from the JSON object ``to_dict`` writes.

        Args:
            data: The JSON object.

        Returns:
            The record.

        Raises:
            pydantic.ValidationError: If a field is missing or holds an invalid value.
        """
        return read_record(cls, data)


def _validate_dm_inputs(
    losses_a: HostArrayLike | ArrayLike,
    losses_b: HostArrayLike | ArrayLike,
    *,
    horizon: int,
    variance_estimator: str,
    alpha: float,
    alternative: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Validate paired forecast loss series and Diebold-Mariano hyperparameters."""
    a, b = _validate_paired_series(
        losses_a,
        losses_b,
        names="losses_a and losses_b",
        min_size_message="diebold_mariano_test requires at least 2 observations",
        alpha=alpha,
        alternative=alternative,
    )
    valid_horizon = validate_positive_int(horizon, "horizon")
    if valid_horizon >= a.size:
        msg = f"horizon must be an integer satisfying 1 <= horizon < {a.size}, got {horizon}"
        raise ValueError(msg)
    if variance_estimator not in ("rectangular", "bartlett"):
        msg = f"variance_estimator must be 'rectangular' or 'bartlett', got {variance_estimator!r}"
        raise ValueError(msg)
    return a, b, valid_horizon


def _long_run_variance_of_mean(
    centered: np.ndarray,
    *,
    horizon: int,
    variance_estimator: Literal["rectangular", "bartlett"],
) -> float:
    """Estimate ``Var(d_bar)`` from centered loss differentials up to lag ``horizon - 1``.

    Uses ``1 / T`` autocovariance normalization (Diebold & Mariano 1995 Eq. 4;
    Harvey, Leybourne & Newbold 1997 Eq. 5) with either unit (``"rectangular"``)
    or Newey-West Bartlett ``1 - k / horizon`` lag weights.
    """
    n_obs = int(centered.size)
    gamma0_sum = float(np.dot(centered, centered))
    weighted_lag_sum = 0.0
    for lag in range(1, horizon):
        weight = 1.0 if variance_estimator == "rectangular" else 1.0 - float(lag) / float(horizon)
        weighted_lag_sum += weight * float(np.dot(centered[lag:], centered[:-lag]))
    return (gamma0_sum + 2.0 * weighted_lag_sum) / float(n_obs * n_obs)


def diebold_mariano_test(  # noqa: DOC502
    losses_a: HostArrayLike | ArrayLike,
    losses_b: HostArrayLike | ArrayLike,
    *,
    horizon: int = 1,
    hln_correction: bool = True,
    variance_estimator: Literal["rectangular", "bartlett"] = "rectangular",
    alpha: float = 0.05,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
) -> DieboldMarianoResult:
    """Diebold-Mariano test of equal predictive accuracy with optional HLN correction.

    Tests ``H_0: E[losses_a - losses_b] == 0`` for serially correlated ``h``-step-ahead
    forecast loss differentials ``d_t = losses_a[t] - losses_b[t]`` (Diebold and
    Mariano, *JBES* 1995). With ``hln_correction=True`` (default), scales the test
    statistic by the Harvey, Leybourne, and Newbold (*IJF* 1997, Eq. 9) multiplier
    ``sqrt((T + 1 - 2h + h(h - 1) / T) / T)`` and evaluates p-values and confidence
    intervals against Student-``t_{T-1}``; at ``horizon=1`` this reduces exactly to the
    paired Student-t test on ``d_t``.

    With ``variance_estimator="rectangular"`` (default, matching Harvey et al. 1997
    Eq. 5), if the truncated spectral variance estimate is non-positive on non-constant
    differentials, returns ``NaN`` for ``statistic``, ``p_value``, ``se``, and the
    confidence bounds. Pass ``variance_estimator="bartlett"`` to use guaranteed
    positive semi-definite Newey-West (1987) lag weights ``1 - k / horizon``.

    Args:
        losses_a: Time series of per-step losses for forecast A (length ``T >= 2``).
        losses_b: Time series of per-step losses for forecast B (same length ``T``).
        horizon: Forecast horizon ``h`` (``1 <= h < T``; default ``1``).
        hln_correction: Apply Harvey-Leybourne-Newbold finite-sample scaling and
            Student-``t_{T-1}`` critical values (default ``True``).
        variance_estimator: Long-run variance kernel: ``"rectangular"`` (default,
            DM/HLN truncated autocovariances) or ``"bartlett"`` (Newey-West HAC).
        alpha: Significance threshold in ``(0, 1)`` (default ``0.05``).
        alternative: Alternative hypothesis: ``"two-sided"`` (default), ``"greater"``
            (``E[d] > 0``, favoring B), or ``"less"`` (``E[d] < 0``, favoring A).

    Returns:
        :class:`DieboldMarianoResult` containing the test statistic, p-value, mean
        differential, long-run standard error, degrees of freedom, confidence interval,
        and significance flag.

    Raises:
        ValueError: If inputs are not finite 1-D arrays of matching length ``>= 2``,
            ``horizon`` is outside ``[1, T - 1]``, or ``variance_estimator`` /
            ``alpha`` / ``alternative`` is invalid.
    """
    a, b, valid_horizon = _validate_dm_inputs(
        losses_a,
        losses_b,
        horizon=horizon,
        variance_estimator=variance_estimator,
        alpha=alpha,
        alternative=alternative,
    )
    diffs = a - b
    n_obs = int(diffs.size)
    df: int | None = n_obs - 1 if hln_correction else None
    dist = norm() if df is None else student_t(df)
    mean_diff = float(np.mean(diffs))
    centered = diffs - mean_diff

    se_iid = math.sqrt(float(np.dot(centered, centered)) / float(n_obs * (n_obs - 1)))
    if _is_essentially_constant(se_iid, mean_diff):
        stat, p_val, ci_lo, ci_hi = _location_test_p_and_ci(
            mean_diff, 0.0, dist, alpha=alpha, alternative=alternative
        )
        return DieboldMarianoResult(
            statistic=stat,
            p_value=p_val,
            mean_diff=mean_diff,
            se=0.0,
            df=df,
            horizon=valid_horizon,
            ci_lower=ci_lo,
            ci_upper=ci_hi,
            significant=p_val < alpha,
        )

    v_hat = _long_run_variance_of_mean(
        centered, horizon=valid_horizon, variance_estimator=variance_estimator
    )
    if v_hat <= 0.0:
        return DieboldMarianoResult(
            statistic=math.nan,
            p_value=math.nan,
            mean_diff=mean_diff,
            se=math.nan,
            df=df,
            horizon=valid_horizon,
            ci_lower=math.nan,
            ci_upper=math.nan,
            significant=False,
        )

    se = math.sqrt(v_hat)
    if hln_correction:
        hln_factor = math.sqrt(
            (
                float(n_obs + 1 - 2 * valid_horizon)
                + float(valid_horizon * (valid_horizon - 1)) / float(n_obs)
            )
            / float(n_obs)
        )
        se = se / hln_factor

    stat, p_val, ci_lo, ci_hi = _location_test_p_and_ci(
        mean_diff, se, dist, alpha=alpha, alternative=alternative
    )
    return DieboldMarianoResult(
        statistic=stat,
        p_value=p_val,
        mean_diff=mean_diff,
        se=se,
        df=df,
        horizon=valid_horizon,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        significant=p_val < alpha,
    )


__all__ = ["DieboldMarianoResult", "diebold_mariano_test"]
