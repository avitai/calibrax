"""Verification that calibrax metrics and statistics run cleanly under debug_nans and strict dtype."""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp
import pytest

from calibrax.metrics._utils import (
    excluded_difference,
    nan_when_empty,
    safe_log,
    sample_keep_mask,
    substitute_excluded,
)
from calibrax.metrics.functional import (
    average_fold_error,
    bedroc,
    censored_coverage_bounds,
    delta_auprc,
    empirical_power,
    enrichment_factor,
    exceedance_calibration,
    fair_crps,
    geometric_mean_fold_error,
    grassmann_distance,
    harrell_c_index,
    interval_censored_coverage_bounds,
    interval_violation_rate,
    macro_relative_absolute_error,
    mean_error,
    r_squared_adjusted,
    relative_absolute_error,
    reverse_kaplan_meier,
    roc_auc,
    seismic_wasserstein2_misfit,
    sequential_discovery_nauc,
    sequential_shortfall,
    sinkhorn_divergence,
    spread_skill_ratio,
    ultrahyperbolic_distance,
    uno_c_index,
    within_fold_fraction,
)
from calibrax.metrics.functional.information import cross_entropy, entropy
from calibrax.statistics import (
    benjamini_hochberg_adjust,
    bootstrap_interval,
    empirical_bernstein_cs,
    f_survival,
    hedged_betting_cs,
    holm_bonferroni_adjust,
    midranks,
    target_decoy_qvalues,
)


def test_functional_metrics_run_cleanly_under_debug_nans() -> None:
    """Valid metric inputs never materialize eager NaN under ``jax.debug_nans(True)``."""
    with jax.debug_nans(True):
        assert float(nan_when_empty(jnp.asarray(2.0), jnp.ones(3))) == 2.0
        assert float(safe_log(jnp.asarray(1.0), eps=None)) == 0.0
        assert float(safe_log(jnp.asarray(0.0), eps=None)) == 0.0
        assert bool(jnp.isfinite(entropy(jnp.array([0.5, 0.5]))))
        assert bool(jnp.isfinite(cross_entropy(jnp.array([0.5, 0.5]), jnp.array([0.4, 0.6]))))

        ens = jnp.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]], dtype=jnp.float32)
        tgt = jnp.array([3.5, 6.5], dtype=jnp.float32)
        val_crps, grad_crps = jax.value_and_grad(fair_crps)(ens, tgt)
        assert bool(jnp.isfinite(val_crps))
        assert bool(jnp.all(jnp.isfinite(grad_crps)))
        assert bool(jnp.isfinite(spread_skill_ratio(ens, tgt)))
        assert bool(jnp.isfinite(spread_skill_ratio(ens, tgt, weights=jnp.array([1.0, 2.0]))))

        pts_a = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)
        pts_b = jnp.array([[0.1, 0.2], [1.1, 0.1], [0.2, 0.9]], dtype=jnp.float32)
        assert bool(jnp.isfinite(sinkhorn_divergence(pts_a, pts_b, regularization=0.5)))

        scores = jnp.array([0.1, 0.4, 0.7, 0.9], dtype=jnp.float32)
        labels = jnp.array([0.0, 0.0, 1.0, 1.0], dtype=jnp.float32)
        assert bool(jnp.isfinite(roc_auc(scores, labels)))
        assert bool(jnp.isfinite(delta_auprc(scores, labels)))
        assert bool(
            jnp.isfinite(
                exceedance_calibration(
                    jnp.array([0.2, 0.8]),
                    jnp.array([0.0, 2.0]),
                    jnp.array([1.0, 3.0]),
                    threshold=1.5,
                )
            )
        )
        assert bool(jnp.isfinite(empirical_power(jnp.array([1, 0, 1]), jnp.array([1, 1, 0]))))
        assert bool(jnp.isfinite(bedroc(scores, labels)))
        assert bool(jnp.isfinite(enrichment_factor(scores, labels, fraction=0.5)))
        assert bool(
            jnp.isfinite(sequential_discovery_nauc(jnp.array([1.0, 2.0]), total_actives=2.0))
        )
        assert bool(
            jnp.isfinite(
                sequential_shortfall(
                    jnp.array([1.0, 2.0]), oracle_cumulative_hits=jnp.array([1.0, 2.0])
                )
            )
        )


def test_regression_manifold_survival_and_statistics_run_cleanly_under_debug_nans() -> None:
    """Regression, manifold, survival, and statistics avoid eager NaNs on valid inputs."""
    with jax.debug_nans(True):
        p = jnp.array([1.2, 2.1, 3.3, 4.0], dtype=jnp.float32)
        t = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
        assert bool(jnp.isfinite(mean_error(p, t, weights=jnp.ones(4))))
        assert bool(jnp.isfinite(r_squared_adjusted(p, t, num_predictors=1)))
        assert bool(jnp.isfinite(relative_absolute_error(p, t)))
        assert bool(jnp.isfinite(macro_relative_absolute_error(p[:, None], t[:, None])))
        assert bool(jnp.isfinite(average_fold_error(p, t)))
        assert bool(jnp.isfinite(geometric_mean_fold_error(p, t)))
        assert bool(jnp.isfinite(within_fold_fraction(p, t)))

        u = jnp.eye(3, 2, dtype=jnp.float32)
        v = jnp.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
        assert bool(jnp.isfinite(grassmann_distance(u, v, rank_deficient="nan")))
        p_uh = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        q_uh = jnp.array([1.0, 0.1, 0.0, 0.0], dtype=jnp.float32)
        q_uh = q_uh / jnp.sqrt(q_uh[0] ** 2 + q_uh[1] ** 2 - q_uh[2] ** 2 - q_uh[3] ** 2)
        assert bool(
            jnp.isfinite(ultrahyperbolic_distance(p_uh, q_uh, signature=(2, 2), disconnected="nan"))
        )
        traces = jnp.array([[0.1, 0.5, 0.4], [0.2, 0.6, 0.2]], dtype=jnp.float32)
        assert bool(jnp.isfinite(seismic_wasserstein2_misfit(traces, traces)))

        scores = jnp.array([0.1, 0.4, 0.7, 0.9], dtype=jnp.float32)
        times = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
        events = jnp.array([1, 1, 0, 1], dtype=jnp.int32)
        assert bool(jnp.isfinite(harrell_c_index(scores, times, event_indicator=events)))
        assert bool(jnp.all(jnp.isfinite(reverse_kaplan_meier(times, events))))
        assert bool(jnp.isfinite(uno_c_index(scores, times, events)))
        lo_c, hi_c = censored_coverage_bounds(jnp.array([0.5, 1.5, 2.5, 3.5]), times, events)
        assert bool(jnp.isfinite(lo_c))
        assert bool(jnp.isfinite(hi_c))
        lo_i, hi_i = interval_censored_coverage_bounds(
            jnp.array([0.0, 1.0]),
            jnp.array([2.0, 3.0]),
            jnp.array([0.5, 1.5]),
            jnp.array([1.5, 2.5]),
        )
        assert bool(jnp.isfinite(lo_i))
        assert bool(jnp.isfinite(hi_i))
        assert bool(
            jnp.isfinite(
                interval_violation_rate(
                    jnp.array([1.0, 2.0]), jnp.array([0.0, 1.0]), jnp.array([2.0, 3.0])
                )
            )
        )

        sample = jnp.array([1.0, 2.0, 3.5, 5.0, 8.0, 11.0], dtype=jnp.float32)
        ci_p = bootstrap_interval(jnp.mean, sample, key=jax.random.key(0), num_resamples=64)
        ci_b = bootstrap_interval(
            jnp.mean, sample, key=jax.random.key(0), num_resamples=64, method="bca"
        )
        assert bool(jnp.isfinite(ci_p.lower))
        assert bool(jnp.isfinite(ci_b.lower))
        assert bool(jnp.all(jnp.isfinite(midranks(sample, mask=jnp.ones(6, dtype=bool)))))

        stream = jnp.array([0.2, 0.4, 0.6, 0.8, 0.5], dtype=jnp.float32)
        eb = empirical_bernstein_cs(stream, alpha=0.1)
        hb = hedged_betting_cs(stream, alpha=0.1, grid_size=21)
        assert bool(jnp.all(jnp.isfinite(eb.lower)))
        assert bool(jnp.all(jnp.isfinite(hb.lower)))

        pvals = jnp.array([0.01, 0.04, 0.2, 0.5], dtype=jnp.float32)
        assert bool(jnp.all(jnp.isfinite(benjamini_hochberg_adjust(pvals))))
        assert bool(jnp.all(jnp.isfinite(holm_bonferroni_adjust(pvals))))
        assert bool(jnp.isfinite(f_survival(jnp.asarray(2.5), jnp.asarray(3.0), jnp.asarray(10.0))))
        assert bool(
            jnp.all(
                jnp.isfinite(
                    target_decoy_qvalues(
                        jnp.array([5.0, 4.0, 3.0, 2.0]), jnp.array([False, True, False, True])
                    )
                )
            )
        )


@pytest.mark.parametrize("method", ["percentile", "bca"])
def test_bootstrap_interval_strict_dtype_promotion_int32_and_float64(
    method: Literal["percentile", "bca"],
) -> None:
    """``bootstrap_interval`` traces cleanly under strict dtype promotion on int32 and float64."""
    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        int_data = jnp.array([1, 2, 3, 5, 8, 13], dtype=jnp.int32)
        ci_int = bootstrap_interval(
            jnp.sum, int_data, key=jax.random.key(1), num_resamples=64, method=method
        )
        assert ci_int.lower.dtype == jnp.float32
        assert ci_int.upper.dtype == jnp.float32
        assert float(ci_int.lower) <= float(ci_int.value) <= float(ci_int.upper)

    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        f64_data = jnp.array([1.0, 2.5, 4.0, 7.5, 11.0, 16.0], dtype=jnp.float64)
        ci_f64 = bootstrap_interval(
            jnp.mean, f64_data, key=jax.random.key(2), num_resamples=64, method=method
        )
        assert ci_f64.value.dtype == jnp.float64
        assert ci_f64.lower.dtype == jnp.float64
        assert ci_f64.upper.dtype == jnp.float64
        assert float(ci_f64.lower) <= float(ci_f64.value) <= float(ci_f64.upper)
        # Exact dyadic sum 42.0 / 6 == 7.0 in IEEE-754 binary64.
        assert float(ci_f64.value) == 7.0

    # Regression: sub-32-bit float statistics promote to float32 so quantile indices
    # and BCa ndtri never overflow float16 or lose integer precision in bfloat16.
    bf16_data = jnp.array([0.0, 0.0, 0.0, 0.0, 100.0], dtype=jnp.bfloat16)
    ci_bf16 = bootstrap_interval(
        jnp.mean, bf16_data, key=jax.random.key(3), num_resamples=1000, method=method
    )
    assert ci_bf16.lower.dtype == jnp.float32
    assert ci_bf16.upper.dtype == jnp.float32
    assert jnp.isfinite(ci_bf16.lower)
    assert jnp.isfinite(ci_bf16.upper)
    assert float(ci_bf16.lower) <= float(ci_bf16.value) <= float(ci_bf16.upper)


def test_safe_log_float16_preserves_nonzero_penalty() -> None:
    """``safe_log`` clamps positive ``eps`` up to ``finfo(float16).tiny`` so 0 stays penalized."""
    x_f16 = jnp.array([0.0, 1.0], dtype=jnp.float16)
    out = safe_log(x_f16)
    expected_floor_log = jnp.log(jnp.asarray(jnp.finfo(jnp.float16).tiny, dtype=jnp.float16))
    assert out.dtype == jnp.float16
    assert float(out[0]) == float(expected_floor_log)
    assert float(out[1]) == 0.0


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64])
def test_substitute_excluded_and_excluded_difference_strict_promotion(dtype: jnp.dtype) -> None:
    """Masked exclusion helpers trace cleanly under x64 + strict + rank_promotion + debug_nans."""
    with jax.enable_x64(True):
        vals = jnp.array([1.0, 2.0, jnp.nan, 4.0], dtype=dtype)
        other = jnp.array([0.5, 1.0, 0.0, 1.0], dtype=dtype)
        mask = jnp.array([True, True, False, False])
        weights = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=dtype)

        with (
            jax.numpy_dtype_promotion("strict"),
            jax.numpy_rank_promotion("raise"),
            jax.debug_nans(True),
        ):
            sub_mask = substitute_excluded(vals, mask)
            assert sub_mask.dtype == dtype
            assert bool(jnp.all(jnp.isfinite(sub_mask)))
            assert float(sub_mask[2]) == 0.0
            assert float(sub_mask[3]) == 0.0

            # Zero-weighted finite entry (index 1) stays intact for d/dw_i, while zero-weighted NaN goes.
            sub_w = substitute_excluded(vals, None, weights)
            assert sub_w.dtype == dtype
            assert bool(jnp.all(jnp.isfinite(sub_w)))
            assert float(sub_w[1]) == 2.0
            assert float(sub_w[2]) == 0.0

            # Finite inputs to excluded_difference stay debug_nans-clean too.
            finite_vals = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=dtype)
            diff_fin = excluded_difference(finite_vals, other, mask=mask, weights=weights)
            assert diff_fin.dtype == dtype
            assert float(diff_fin[1]) == 1.0
            assert float(diff_fin[2]) == 0.0
            assert float(diff_fin[3]) == 0.0

        # excluded_difference intentionally subtracts before masking (so NaN - other
        # requires debug_nans=False, while strict dtype and rank promotion still hold).
        with jax.numpy_dtype_promotion("strict"), jax.numpy_rank_promotion("raise"):
            diff_m = excluded_difference(vals, other, mask=mask, weights=None)
            assert diff_m.dtype == dtype
            assert bool(jnp.all(jnp.isfinite(diff_m)))
            assert float(diff_m[2]) == 0.0
            assert float(diff_m[3]) == 0.0

            diff_w = excluded_difference(vals, other, mask=None, weights=weights)
            assert diff_w.dtype == dtype
            assert bool(jnp.all(jnp.isfinite(diff_w)))
            assert float(diff_w[1]) == 1.0
            assert float(diff_w[2]) == 0.0

        # Float mask with NaN excludes the NaN entry in sample_keep_mask via as_bool_mask.
        float_mask = jnp.array([1.0, jnp.nan, 0.0, 2.0], dtype=jnp.float32)
        with (
            jax.numpy_dtype_promotion("strict"),
            jax.numpy_rank_promotion("raise"),
            jax.debug_nans(True),
        ):
            kept = sample_keep_mask(vals, mask=float_mask, weights=None)
            assert kept is not None
            assert kept.dtype == jnp.bool_
            assert [bool(v) for v in kept] == [True, False, False, True]
