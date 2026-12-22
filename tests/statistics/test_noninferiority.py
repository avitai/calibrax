"""Tests for Tango (1998) paired non-inferiority and Berger IUT / Holm promotion policy."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import binomtest, norm
from substrax.testing.accuracy import assert_forward_error

from calibrax.statistics import (
    evaluate_promotion_policy,
    holm_bonferroni_adjust,
    PopulationMetricOutcome,
    PromotionDecision,
    PromotionPolicyResult,
    tango_paired_noninferiority,
    TangoNoninferiorityResult,
)


def test_tango_reduces_to_mcnemar_at_zero_margin() -> None:
    """At margin=0 with sufficient discordant pairs, Tango Z equals exact McNemar score."""
    res = tango_paired_noninferiority(n_11=40, n_10=20, n_01=5, n_00=35, margin=0.0, alpha=0.05)
    assert isinstance(res, TangoNoninferiorityResult)
    assert res.method == "tango_score"
    expected_z = (20 - 5) / math.sqrt(20 + 5)
    assert math.isclose(res.z_statistic, expected_z, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(res.p_value, float(norm.sf(expected_z)), rel_tol=1e-12)
    assert res.is_noninferior is True
    assert res.ci_lower < res.diff_estimate < res.ci_upper


def test_tango_small_discordant_falls_back_to_exact_mcnemar() -> None:
    """At margin=0 with discordant_pairs < exact_discordant_threshold, uses exact McNemar."""
    res = tango_paired_noninferiority(
        n_11=80, n_10=6, n_01=1, n_00=13, margin=0.0, alpha=0.05, exact_discordant_threshold=10
    )
    assert res.method == "exact_mcnemar"
    expected_p = float(binomtest(6, 7, p=0.5, alternative="greater").pvalue)
    assert math.isclose(res.p_value, expected_p, rel_tol=1e-12)
    assert res.discordant_pairs == 7


def test_tango_noninferiority_pass_and_fail_and_ci_inversion() -> None:
    """Non-inferiority with positive margin detects pass/fail and CI endpoints invert Z."""
    # Candidate slightly below baseline (-0.01) with 5% non-inferiority margin over N=400.
    passed = tango_paired_noninferiority(n_11=320, n_10=18, n_01=22, n_00=40, margin=0.05)
    assert passed.is_noninferior is True
    assert passed.ci_lower > -0.05

    # Candidate degrades by -0.08 with 3% margin -> fails non-inferiority.
    failed = tango_paired_noninferiority(n_11=250, n_10=10, n_01=42, n_00=98, margin=0.03)
    assert failed.is_noninferior is False
    assert failed.p_value > 0.5
    assert failed.ci_lower < failed.diff_estimate < failed.ci_upper


def test_tango_input_validation() -> None:
    """Negative counts, zero total, invalid margin, and invalid alpha raise ValueError."""
    with pytest.raises(ValueError, match="non-negative"):
        tango_paired_noninferiority(-1, 5, 5, 10, margin=0.05)
    with pytest.raises(ValueError, match="at least one pair"):
        tango_paired_noninferiority(0, 0, 0, 0, margin=0.05)
    with pytest.raises(ValueError, match="margin"):
        tango_paired_noninferiority(10, 5, 5, 10, margin=-0.01)
    with pytest.raises(ValueError, match="alpha"):
        tango_paired_noninferiority(10, 5, 5, 10, margin=0.05, alpha=1.0)


def test_evaluate_promotion_policy_iut_promote_and_holm_rollback() -> None:
    """Berger IUT promotes without multiplicity penalty; Holm FWER triggers rollback."""
    # Five populations each at p=0.04 < alpha_promote=0.05 -> PROMOTE under IUT!
    outcomes = tuple(
        PopulationMetricOutcome(
            population_id=f"pop_{i}",
            p_value=0.04,
            passed_noninferiority=True,
            regression_p_value=0.40,
        )
        for i in range(5)
    )
    promoted = evaluate_promotion_policy(outcomes, alpha_promote=0.05, alpha_rollback=0.05)
    assert isinstance(promoted, PromotionPolicyResult)
    assert promoted.decision is PromotionDecision.PROMOTE
    assert promoted.failed_populations == ()
    assert promoted.rollback_populations == ()

    # One population fails non-inferiority, no Holm-significant regression -> HOLD.
    hold_outcomes = (
        PopulationMetricOutcome(
            population_id="pop_a", p_value=0.01, passed_noninferiority=True, regression_p_value=0.5
        ),
        PopulationMetricOutcome(
            population_id="pop_b", p_value=0.12, passed_noninferiority=False, regression_p_value=0.2
        ),
    )
    held = evaluate_promotion_policy(hold_outcomes, alpha_promote=0.05, alpha_rollback=0.05)
    assert held.decision is PromotionDecision.HOLD
    assert held.failed_populations == ("pop_b",)

    # One population has a Holm-significant regression (p=0.005 * 2 = 0.01 <= 0.05) -> ROLLBACK.
    rollback_outcomes = (
        PopulationMetricOutcome(
            population_id="pop_a",
            p_value=0.01,
            passed_noninferiority=True,
            regression_p_value=0.5,
        ),
        PopulationMetricOutcome(
            population_id="pop_b",
            p_value=0.80,
            passed_noninferiority=False,
            regression_p_value=0.005,
        ),
    )
    rolled = evaluate_promotion_policy(rollback_outcomes, alpha_promote=0.05, alpha_rollback=0.05)
    assert rolled.decision is PromotionDecision.ROLLBACK
    assert rolled.rollback_populations == ("pop_b",)
    assert math.isclose(rolled.adjusted_regression_p_values["pop_b"], 0.01, rel_tol=1e-6)


def test_evaluate_promotion_policy_validation() -> None:
    """Empty outcomes or duplicate population_id raise ValueError."""
    with pytest.raises(ValueError, match="at least one"):
        evaluate_promotion_policy(())
    dup = (
        PopulationMetricOutcome(population_id="p1", p_value=0.01, passed_noninferiority=True),
        PopulationMetricOutcome(population_id="p1", p_value=0.02, passed_noninferiority=True),
    )
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_promotion_policy(dup)


def test_holm_bonferroni_adjust_exact_jit_vmap_and_validation() -> None:
    """Holm-Bonferroni step-down adjustment matches exact formula under jit, vmap, and x64."""
    raw = np.array([0.04, 0.01, 0.03, 0.20], dtype=np.float64)
    # Sorted: (0.01, 0.03, 0.04, 0.20); multipliers (4, 3, 2, 1) -> (0.04, 0.09, 0.08->0.09, 0.20)
    expected = np.array([0.09, 0.04, 0.09, 0.20], dtype=np.float64)

    res_f32 = holm_bonferroni_adjust(jnp.asarray(raw, dtype=jnp.float32))
    with jax.enable_x64(True):
        res_f64 = holm_bonferroni_adjust(jnp.asarray(raw, dtype=jnp.float64))
    assert_forward_error(
        res_f32,
        res_f64,
        condition=4.0,
        what="holm_bonferroni_adjust",
    )
    np.testing.assert_allclose(np.asarray(res_f64), expected, rtol=1e-12, atol=1e-12)

    jitted = jax.jit(holm_bonferroni_adjust)(jnp.asarray(raw, dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(jitted), np.asarray(res_f32), rtol=1e-6, atol=1e-6)

    batch = jnp.asarray([[0.01, 0.04], [0.5, 0.8]], dtype=jnp.float32)
    vmapped = jax.vmap(holm_bonferroni_adjust)(batch)
    assert vmapped.shape == (2, 2)

    assert holm_bonferroni_adjust(jnp.zeros((0,), dtype=jnp.float32)).shape == (0,)
    assert bool(
        jnp.all(jnp.isnan(holm_bonferroni_adjust(jnp.array([0.1, 1.2], dtype=jnp.float32))))
    )


def test_holm_bonferroni_textbook_1979_and_host_jit_parity() -> None:
    """Verify Holm (1979) textbook example and exact parity between jitted and host paths."""
    # Holm (1979): raw [0.01, 0.04, 0.03, 0.005] -> sorted (0.005, 0.01, 0.03, 0.04)
    # * (4, 3, 2, 1) = (0.02, 0.03, 0.06, 0.04->0.06) -> [0.03, 0.06, 0.06, 0.02].
    raw = [0.01, 0.04, 0.03, 0.005]
    expected = [0.03, 0.06, 0.06, 0.02]
    with jax.enable_x64(True):
        jit_adj = jax.jit(holm_bonferroni_adjust)(jnp.asarray(raw, dtype=jnp.float64))
    np.testing.assert_allclose(np.asarray(jit_adj), expected, rtol=1e-15, atol=1e-15)

    outcomes = tuple(
        PopulationMetricOutcome(
            population_id=f"p{i}",
            p_value=0.001,
            passed_noninferiority=True,
            regression_p_value=p_reg,
        )
        for i, p_reg in enumerate(raw)
    )
    host_res = evaluate_promotion_policy(outcomes, alpha_promote=0.05, alpha_rollback=0.05)
    host_adj = [host_res.adjusted_regression_p_values[f"p{i}"] for i in range(len(raw))]
    np.testing.assert_allclose(host_adj, np.asarray(jit_adj), rtol=0.0, atol=0.0)
    assert host_res.decision is PromotionDecision.ROLLBACK
    assert host_res.rollback_populations == ("p0", "p3")


def test_evaluate_promotion_policy_preserves_float64_holm_threshold() -> None:
    """Float64 Holm adjustment discriminates exact <= threshold where float32 rounds above."""
    threshold = 0.05 / 3.0
    eps = 1e-10
    exact_boundary = (
        PopulationMetricOutcome(
            population_id="p1",
            p_value=0.001,
            passed_noninferiority=True,
            regression_p_value=threshold,
        ),
        PopulationMetricOutcome(
            population_id="p2",
            p_value=0.001,
            passed_noninferiority=True,
            regression_p_value=0.5,
        ),
        PopulationMetricOutcome(
            population_id="p3",
            p_value=0.001,
            passed_noninferiority=True,
            regression_p_value=0.6,
        ),
    )
    above = (
        PopulationMetricOutcome(
            population_id="p1",
            p_value=0.001,
            passed_noninferiority=True,
            regression_p_value=threshold + eps,
        ),
        exact_boundary[1],
        exact_boundary[2],
    )
    res_exact = evaluate_promotion_policy(exact_boundary, alpha_promote=0.05, alpha_rollback=0.05)
    res_above = evaluate_promotion_policy(above, alpha_promote=0.05, alpha_rollback=0.05)
    # In float32, float32(0.05 / 3) * 3 = 0.05000000447 > 0.05 (wrongly PROMOTE); float64 is exact.
    assert res_exact.decision is PromotionDecision.ROLLBACK
    assert res_exact.rollback_populations == ("p1",)
    assert math.isclose(res_exact.adjusted_regression_p_values["p1"], 0.05, rel_tol=1e-15)
    assert res_above.decision is PromotionDecision.PROMOTE
    assert res_above.rollback_populations == ()
