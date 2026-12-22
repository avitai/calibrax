"""Paired binary non-inferiority testing and multi-population promotion governance.

Host-side ``float64`` / SciPy implementations:

- :func:`tango_paired_noninferiority`: Tango (1998, *Statistics in Medicine*
  17(8):891-908) constrained-MLE score test and inverted score confidence
  interval for paired binary proportions, with an exact binomial McNemar
  fallback for small discordant counts when ``margin == 0``.
- :func:`evaluate_promotion_policy`: Multi-population promotion decision combining
  Berger's (1982, *Technometrics*) Intersection-Union Test (IUT) for ``PROMOTE``
  with Holm's (1979) step-down FWER adjustment for ``ROLLBACK``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import jax
import jax.numpy as jnp
from scipy.optimize import brentq
from scipy.stats import binomtest, norm

from calibrax.statistics.significance import holm_bonferroni_adjust


_BOUNDARY_EPS = 1e-12


class PromotionDecision(StrEnum):
    """Governance decision returned by :func:`evaluate_promotion_policy`."""

    PROMOTE = "promote"
    HOLD = "hold"
    ROLLBACK = "rollback"


@dataclass(frozen=True, slots=True, kw_only=True)
class TangoNoninferiorityResult:
    """Result of a paired binary non-inferiority score test (Tango, 1998).

    Attributes:
        diff_estimate: Observed paired difference ``p_candidate - p_baseline = (n_10 - n_01) / N``.
        ci_lower: Lower bound of the two-sided ``(1 - alpha)`` Tango score confidence interval.
        ci_upper: Upper bound of the two-sided ``(1 - alpha)`` Tango score confidence interval.
        p_value: One-sided p-value testing ``H0: p_candidate - p_baseline <= -margin``.
        z_statistic: Tango score z-statistic at ``delta = -margin`` (``NaN`` on exact fallback).
        margin: Non-negative non-inferiority margin ``margin >= 0``.
        is_noninferior: ``True`` when ``p_value <= alpha``.
        method: ``"tango_score"`` or ``"exact_mcnemar"``.
        n_pairs: Total number of paired observations ``n_11 + n_10 + n_01 + n_00``.
        discordant_pairs: Number of discordant pairs ``n_10 + n_01``.
    """

    diff_estimate: float
    ci_lower: float
    ci_upper: float
    p_value: float
    z_statistic: float
    margin: float
    is_noninferior: bool
    method: Literal["tango_score", "exact_mcnemar"]
    n_pairs: int
    discordant_pairs: int


@dataclass(frozen=True, slots=True, kw_only=True)
class PopulationMetricOutcome:
    """Per-population test outcomes supplied to :func:`evaluate_promotion_policy`.

    Attributes:
        population_id: Generic population/stratum identifier (unique within a policy call).
        p_value: One-sided non-inferiority p-value in ``[0, 1]`` for this population.
        passed_noninferiority: Whether this population met its non-inferiority requirement.
        regression_p_value: Optional one-sided regression p-value in ``[0, 1]`` for rollback
            monitoring; ``None`` omits this population from the Holm rollback family.
    """

    population_id: str
    p_value: float
    passed_noninferiority: bool
    regression_p_value: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class PromotionPolicyResult:
    """Outcome of :func:`evaluate_promotion_policy`.

    Attributes:
        decision: ``PROMOTE``, ``HOLD``, or ``ROLLBACK``.
        failed_populations: Population IDs that failed the IUT non-inferiority requirement.
        rollback_populations: Population IDs rejected by Holm-Bonferroni rollback monitoring.
        adjusted_regression_p_values: Holm-adjusted regression p-values keyed by population ID.
    """

    decision: PromotionDecision
    failed_populations: tuple[str, ...]
    rollback_populations: tuple[str, ...]
    adjusted_regression_p_values: Mapping[str, float]


def _tango_q01(n_10: int, n_01: int, total: int, delta: float) -> float:
    """Closed-form Tango (1998, Eq. 4) constrained MLE for ``q_01 = P(Y_cand=0, Y_base=1)``."""
    a_coef = 2.0 * float(total)
    b_coef = 2.0 * float(total) * delta - float(n_10 + n_01) - float(n_10 - n_01) * delta
    c_coef = -float(n_01) * delta * (1.0 - delta)
    disc = max(b_coef * b_coef - 4.0 * a_coef * c_coef, 0.0)
    q_01 = (-b_coef + math.sqrt(disc)) / (2.0 * a_coef)
    lower_bound = max(0.0, -delta)
    upper_bound = 0.5 * (1.0 - delta)
    return min(max(q_01, lower_bound), upper_bound)


def _tango_score_z(n_10: int, n_01: int, total: int, delta: float) -> float:
    """Evaluate Tango's constrained-MLE score statistic ``Z(delta)``."""
    q_01 = _tango_q01(n_10, n_01, total, delta)
    variance_term = max(2.0 * q_01 + delta * (1.0 - delta), 0.0)
    numerator = float(n_10 - n_01) - float(total) * delta
    if variance_term <= _BOUNDARY_EPS:
        if abs(numerator) <= _BOUNDARY_EPS:
            return 0.0
        return math.copysign(math.inf, numerator)
    return numerator / math.sqrt(float(total) * variance_term)


def _invert_tango_bound(
    n_10: int,
    n_01: int,
    total: int,
    target_z: float,
    *,
    search_low: float,
    search_high: float,
) -> float:
    """Invert ``Z(delta) = target_z`` monotonically on ``[search_low, search_high]``."""
    lo = max(-1.0 + _BOUNDARY_EPS, search_low)
    hi = min(1.0 - _BOUNDARY_EPS, search_high)
    if hi <= lo:
        return 0.5 * (lo + hi)

    def _residual(delta: float) -> float:
        return _tango_score_z(n_10, n_01, total, delta) - target_z

    f_lo = _residual(lo)
    f_hi = _residual(hi)
    if f_lo <= 0.0:
        return lo
    if f_hi >= 0.0:
        return hi
    return float(brentq(_residual, lo, hi, xtol=1e-12, rtol=1e-12))


def tango_paired_noninferiority(
    n_11: int,
    n_10: int,
    n_01: int,
    n_00: int,
    *,
    margin: float,
    alpha: float = 0.05,
    exact_discordant_threshold: int = 10,
) -> TangoNoninferiorityResult:
    """Paired binary non-inferiority test via Tango's (1998) constrained-MLE score method.

    Tests ``H0: p_candidate - p_baseline <= -margin`` against
    ``H1: p_candidate - p_baseline > -margin`` on a ``2 x 2`` paired table where
    ``n_11`` counts both-pass pairs, ``n_10`` counts candidate-only passes,
    ``n_01`` counts baseline-only passes, and ``n_00`` counts both-fail pairs.
    When ``margin == 0`` and ``n_10 + n_01 < exact_discordant_threshold``, falls
    back to the exact one-sided binomial McNemar test.

    Args:
        n_11: Pairs where both candidate and baseline pass.
        n_10: Pairs where candidate passes and baseline fails.
        n_01: Pairs where baseline passes and candidate fails.
        n_00: Pairs where both candidate and baseline fail.
        margin: Non-negative non-inferiority margin in ``[0, 1)``.
        alpha: One-sided significance level in ``(0, 1)`` (default ``0.05``).
        exact_discordant_threshold: Minimum discordant pairs required to use the
            asymptotic score test when ``margin == 0`` (default ``10``).

    Returns:
        :class:`TangoNoninferiorityResult` with score statistic, p-value, and Tango CI.

    Raises:
        ValueError: If any count is negative, total pairs is zero, ``margin`` is outside
            ``[0, 1)``, or ``alpha`` is outside ``(0, 1)``.
    """
    counts = (n_11, n_10, n_01, n_00)
    if any(c < 0 for c in counts):
        msg = f"paired contingency counts must be non-negative, got {counts}"
        raise ValueError(msg)
    total = n_11 + n_10 + n_01 + n_00
    if total < 1:
        msg = "paired contingency table must contain at least one pair"
        raise ValueError(msg)
    if not (math.isfinite(margin) and 0.0 <= margin < 1.0):
        msg = f"margin must be finite and in [0, 1), got {margin}"
        raise ValueError(msg)
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        msg = f"alpha must be finite and in (0, 1), got {alpha}"
        raise ValueError(msg)

    discordant = n_10 + n_01
    diff_est = float(n_10 - n_01) / float(total)
    z_crit = float(norm.isf(0.5 * alpha))
    ci_lower = _invert_tango_bound(n_10, n_01, total, z_crit, search_low=-1.0, search_high=diff_est)
    ci_upper = _invert_tango_bound(n_10, n_01, total, -z_crit, search_low=diff_est, search_high=1.0)

    if margin == 0.0 and discordant < exact_discordant_threshold:
        p_val = (
            1.0
            if discordant == 0
            else float(binomtest(n_10, discordant, p=0.5, alternative="greater").pvalue)
        )
        return TangoNoninferiorityResult(
            diff_estimate=diff_est,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            p_value=p_val,
            z_statistic=math.nan,
            margin=margin,
            is_noninferior=p_val <= alpha,
            method="exact_mcnemar",
            n_pairs=total,
            discordant_pairs=discordant,
        )

    z_stat = _tango_score_z(n_10, n_01, total, -margin)
    p_val = float(norm.sf(z_stat))
    return TangoNoninferiorityResult(
        diff_estimate=diff_est,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        p_value=p_val,
        z_statistic=z_stat,
        margin=margin,
        is_noninferior=p_val <= alpha,
        method="tango_score",
        n_pairs=total,
        discordant_pairs=discordant,
    )


def _validate_unit_prob(value: float, *, label: str, population_id: str) -> None:
    if not (math.isfinite(value) and 0.0 <= value <= 1.0):
        msg = f"{label} for {population_id!r} must be in [0, 1], got {value}"
        raise ValueError(msg)


def _collect_policy_inputs(
    outcomes: Sequence[PopulationMetricOutcome],
    *,
    alpha_promote: float,
) -> tuple[list[str], list[str], list[float]]:
    seen_ids: set[str] = set()
    failed: list[str] = []
    reg_ids: list[str] = []
    reg_pvals: list[float] = []
    for item in outcomes:
        if item.population_id in seen_ids:
            msg = f"duplicate population_id {item.population_id!r} in outcomes"
            raise ValueError(msg)
        seen_ids.add(item.population_id)
        _validate_unit_prob(item.p_value, label="p_value", population_id=item.population_id)
        if not (item.passed_noninferiority and item.p_value <= alpha_promote):
            failed.append(item.population_id)
        if item.regression_p_value is not None:
            _validate_unit_prob(
                item.regression_p_value,
                label="regression_p_value",
                population_id=item.population_id,
            )
            reg_ids.append(item.population_id)
            reg_pvals.append(item.regression_p_value)
    return failed, reg_ids, reg_pvals


def evaluate_promotion_policy(
    outcomes: Sequence[PopulationMetricOutcome],
    *,
    alpha_promote: float = 0.05,
    alpha_rollback: float = 0.05,
) -> PromotionPolicyResult:
    """Combine Berger's (1982) IUT promotion rule with Holm's (1979) FWER rollback rule.

    - **Rollback (Holm FWER):** If any population supplies ``regression_p_value`` and its
      Holm-Bonferroni adjusted p-value is ``<= alpha_rollback``, return ``ROLLBACK``.
    - **Promote (Berger IUT):** Otherwise, if every population satisfies
      ``passed_noninferiority`` and ``p_value <= alpha_promote``, return ``PROMOTE``
      (under the Intersection-Union Test, level-``alpha`` testing of every component
      hypothesis controls the composite Type-I error at ``alpha`` without multiplicity penalty).
    - **Hold:** Otherwise return ``HOLD``.

    Args:
        outcomes: Non-empty sequence of per-population outcomes with unique ``population_id``.
        alpha_promote: Per-population IUT promotion threshold in ``(0, 1)`` (default ``0.05``).
        alpha_rollback: Family-wise Holm rollback threshold in ``(0, 1)`` (default ``0.05``).

    Returns:
        :class:`PromotionPolicyResult` containing the decision and per-population diagnostics.

    Raises:
        ValueError: If ``outcomes`` is empty, contains duplicate ``population_id`` values, or
            has invalid alpha/p-value bounds.
    """
    if not outcomes:
        msg = "outcomes must contain at least one PopulationMetricOutcome"
        raise ValueError(msg)
    for label, level in (("alpha_promote", alpha_promote), ("alpha_rollback", alpha_rollback)):
        if not (math.isfinite(level) and 0.0 < level < 1.0):
            msg = f"{label} must be finite and in (0, 1), got {level}"
            raise ValueError(msg)

    failed, reg_ids, reg_pvals = _collect_policy_inputs(outcomes, alpha_promote=alpha_promote)
    adjusted_map: dict[str, float] = {}
    rollback: list[str] = []
    if reg_pvals:
        # Run the shared Holm-Bonferroni kernel under scoped float64 so rollback
        # boundaries near alpha_rollback (e.g. 0.05 / 3) are never quantized in float32.
        with jax.enable_x64(True):
            adjusted_arr = holm_bonferroni_adjust(jnp.asarray(reg_pvals, dtype=jnp.float64))
        for pop_id, adj_p in zip(reg_ids, [float(v) for v in adjusted_arr], strict=True):
            adjusted_map[pop_id] = adj_p
            if adj_p <= alpha_rollback:
                rollback.append(pop_id)

    if rollback:
        decision = PromotionDecision.ROLLBACK
    elif not failed:
        decision = PromotionDecision.PROMOTE
    else:
        decision = PromotionDecision.HOLD

    return PromotionPolicyResult(
        decision=decision,
        failed_populations=tuple(failed),
        rollback_populations=tuple(rollback),
        adjusted_regression_p_values=adjusted_map,
    )
