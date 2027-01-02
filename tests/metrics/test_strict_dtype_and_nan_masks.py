"""Regression tests for NaN-safe boolean masks and strict dtype promotion."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from substrax.math import working_float_dtype

from calibrax.metrics._utils import (
    _promote_working_float,
    coefficient_of_determination,
    sample_weights,
    weighted_mean,
)
from calibrax.metrics.functional.calibration import (
    classwise_ece,
    empirical_power,
    exceedance_calibration,
    expected_calibration_error,
    false_discovery_proportion,
)
from calibrax.metrics.functional.classification import (
    average_precision,
    delta_auprc,
    roc_auc,
    softmax_cross_entropy,
)
from calibrax.metrics.functional.divergence import sinkhorn_plan, unbalanced_sinkhorn_plan
from calibrax.metrics.functional.image import ssim
from calibrax.metrics.functional.ranking import (
    bedroc,
    enrichment_factor,
    ndcg,
    sequential_discovery_nauc,
    sequential_shortfall,
)
from calibrax.metrics.functional.regression import r_squared_adjusted, relative_absolute_error
from calibrax.metrics.functional.statistical import (
    concordance_correlation,
    kendall_tau,
    pearson_correlation,
    spearman_rank_correlation,
)
from calibrax.metrics.functional.survival import (
    censored_coverage_bounds,
    harrell_c_index,
    interval_censored_coverage_bounds,
    reverse_kaplan_meier,
    uno_c_index,
)
from calibrax.metrics.functional.uncertainty import (
    area_under_risk_coverage,
    interval_violation_rate,
)
from calibrax.metrics.stateful._streaming import moments_from_batch, moments_summary
from calibrax.statistics.ranks import midranks
from calibrax.statistics.significance import (
    alpha_investing,
    benjamini_hochberg_adjust,
    f_survival,
    holm_bonferroni_adjust,
    target_decoy_qvalues,
)


class TestNanSafeBoolMasks:
    """Verify NaN entries in float masks are treated as False (excluded), never True."""

    def test_sample_weights_and_r2_exclude_nan_mask_entries(self) -> None:
        mask_nan = jnp.array([1.0, 1.0, 1.0, jnp.nan], dtype=jnp.float32)
        mask_bool = jnp.array([True, True, True, False])
        w_nan = sample_weights(mask_nan, None, (4,))
        w_bool = sample_weights(mask_bool, None, (4,))
        assert jnp.array_equal(w_nan, w_bool)

        p = jnp.array([1.0, 2.0, 3.0, jnp.nan], dtype=jnp.float32)
        t = jnp.array([1.0, 2.1, 2.9, 99.0], dtype=jnp.float32)
        r2_nan = coefficient_of_determination(p, t, mask=mask_nan)
        r2_bool = coefficient_of_determination(p, t, mask=mask_bool)
        assert float(r2_nan) == float(r2_bool)

        adj_nan = r_squared_adjusted(p, t, num_predictors=1, mask=mask_nan)
        adj_bool = r_squared_adjusted(p, t, num_predictors=1, mask=mask_bool)
        assert float(adj_nan) == float(adj_bool)

    def test_functional_metrics_exclude_nan_mask_entries(self) -> None:
        mask_nan = jnp.array([1.0, 1.0, 1.0, jnp.nan], dtype=jnp.float32)
        mask_bool = jnp.array([True, True, True, False])

        logits = jnp.array(
            [[2.0, 0.0], [0.0, 2.0], [1.5, 0.5], [jnp.nan, jnp.nan]], dtype=jnp.float32
        )
        labels = jnp.array([0, 1, 0, 1], dtype=jnp.int32)
        assert float(softmax_cross_entropy(logits, labels, mask=mask_nan)) == float(
            softmax_cross_entropy(logits, labels, mask=mask_bool)
        )

        a = jnp.array([1.0, 2.0, 4.0, jnp.nan], dtype=jnp.float32)
        b = jnp.array([1.2, 2.1, 3.8, 100.0], dtype=jnp.float32)
        assert float(relative_absolute_error(a, b, mask=mask_nan)) == float(
            relative_absolute_error(a, b, mask=mask_bool)
        )
        for fn in (
            pearson_correlation,
            spearman_rank_correlation,
            kendall_tau,
            concordance_correlation,
        ):
            assert float(fn(a, b, mask=mask_nan)) == float(fn(a, b, mask=mask_bool))

        lo = jnp.array([0.0, 1.0, 2.0, jnp.nan], dtype=jnp.float32)
        hi = jnp.array([2.0, 3.0, 4.0, jnp.nan], dtype=jnp.float32)
        pred = jnp.array([1.0, 2.0, 3.0, 50.0], dtype=jnp.float32)
        assert interval_censored_coverage_bounds(lo, hi, lo, hi, mask=mask_nan) == (
            interval_censored_coverage_bounds(lo, hi, lo, hi, mask=mask_bool)
        )
        assert float(interval_violation_rate(pred, lo, hi, mask=mask_nan)) == float(
            interval_violation_rate(pred, lo, hi, mask=mask_bool)
        )

    def test_streaming_ranks_and_target_decoy_exclude_nan_mask_entries(self) -> None:
        mask_nan = jnp.array([1.0, 1.0, 1.0, jnp.nan], dtype=jnp.float32)
        mask_bool = jnp.array([True, True, True, False])
        vals = jnp.array([1.0, 3.0, 2.0, jnp.nan], dtype=jnp.float32)

        st_nan = moments_summary(moments_from_batch(vals, mask=mask_nan))
        st_bool = moments_summary(moments_from_batch(vals, mask=mask_bool))
        assert float(st_nan["mean"]) == float(st_bool["mean"])

        r_nan = midranks(vals, mask=mask_nan)
        r_bool = midranks(vals, mask=mask_bool)
        assert jnp.array_equal(r_nan, r_bool, equal_nan=True)

        scores = jnp.array([5.0, 4.0, 3.0, 2.0], dtype=jnp.float32)
        decoy_nan = jnp.array([0.0, 1.0, 0.0, jnp.nan], dtype=jnp.float32)
        decoy_bool = jnp.array([False, True, False, False])
        assert jnp.array_equal(
            target_decoy_qvalues(scores, decoy_nan),
            target_decoy_qvalues(scores, decoy_bool),
        )


class TestStrictDtypePromotionCompliance:
    """Verify mixed-dtype calls trace cleanly under jax.numpy_dtype_promotion('strict')."""

    def test_mixed_dtype_metrics_and_statistics_under_strict_promotion(self) -> None:
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            p_f16 = jnp.array([0.1, 0.4, 0.7, 0.9], dtype=jnp.float16)
            y_i32 = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
            assert jnp.isfinite(expected_calibration_error(p_f16, y_i32, num_bins=4))
            probs_2d = jnp.stack([1.0 - p_f16, p_f16], axis=-1)
            assert jnp.isfinite(classwise_ece(probs_2d, y_i32, num_bins=4))
            assert jnp.isfinite(
                exceedance_calibration(
                    p_f16,
                    jnp.array([0.0, 0.2, 0.8, 1.0], dtype=jnp.float32),
                    jnp.array([0.1, 0.3, 0.9, 1.1], dtype=jnp.float32),
                    threshold=0.5,
                    num_bins=4,
                )
            )
            assert jnp.isfinite(false_discovery_proportion(y_i32, y_i32))
            assert jnp.isfinite(
                empirical_power(jnp.array([False, False, True, True], dtype=jnp.bool_), y_i32)
            )
            assert jnp.isfinite(delta_auprc(p_f16, y_i32))
            assert jnp.isfinite(roc_auc(p_f16, y_i32))
            assert jnp.isfinite(average_precision(p_f16, y_i32))

            img = jnp.ones((16, 16), dtype=jnp.float16) * jnp.float16(0.5)
            assert jnp.isfinite(ssim(img, img.astype(jnp.float32)))

            assert jnp.isfinite(bedroc(p_f16, y_i32, alpha=20.0))
            assert jnp.isfinite(enrichment_factor(p_f16, y_i32, fraction=0.5))
            assert jnp.isfinite(
                sequential_discovery_nauc(jnp.array([1, 2, 2], dtype=jnp.int32), total_actives=2)
            )
            assert jnp.isfinite(
                sequential_shortfall(
                    jnp.array([1, 2, 2], dtype=jnp.int32),
                    oracle_cumulative_hits=jnp.array([1.0, 2.0, 2.0], dtype=jnp.float16),
                )
            )

            times = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float16)
            assert jnp.isfinite(harrell_c_index(p_f16, times, event_indicator=y_i32))
            assert jnp.all(jnp.isfinite(reverse_kaplan_meier(times, y_i32, eval_times=2.5)))
            assert jnp.isfinite(uno_c_index(p_f16, times, y_i32, horizon=3.5))
            lo_b, hi_b = censored_coverage_bounds(p_f16, times, y_i32)
            assert jnp.isfinite(lo_b)
            assert jnp.isfinite(hi_b)
            assert jnp.isfinite(area_under_risk_coverage(p_f16, y_i32))

            pvals = jnp.array([0.01, 0.04, 0.2, 0.8], dtype=jnp.float16)
            assert jnp.all(jnp.isfinite(benjamini_hochberg_adjust(pvals)))
            assert jnp.all(jnp.isfinite(holm_bonferroni_adjust(pvals)))
            assert jnp.isfinite(f_survival(jnp.float16(2.0), jnp.int32(3), jnp.int32(10)))
            assert jnp.all(jnp.isfinite(alpha_investing(pvals).wealth))
            assert jnp.all(jnp.isfinite(midranks(times)))

    @pytest.mark.parametrize("enable_x64", [False, True])
    @pytest.mark.parametrize(
        "in_dtype",
        [jnp.float32, jnp.bfloat16, jnp.float16, jnp.int32, jnp.bool_],
    )
    def test_working_float_dtype_across_input_dtypes_and_x64(
        self, enable_x64: bool, in_dtype: jnp.dtype
    ) -> None:
        """Touched metrics honor working_float_dtype under strict promotion with x64 off and on."""
        with jax.enable_x64(enable_x64), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            # Build clean non-degenerate inputs for every dtype (including bool).
            if in_dtype == jnp.bool_:
                a = jnp.array([False, True, False, True, True], dtype=in_dtype)
                b = jnp.array([False, True, True, True, False], dtype=in_dtype)
                scores = a[:4]
                rel = jnp.array([True, False, True, False], dtype=in_dtype)
                cost = jnp.array([[False, True], [True, False]], dtype=in_dtype)
            elif in_dtype == jnp.int32:
                a = jnp.array([1, 2, 4, 5, 8], dtype=in_dtype)
                b = jnp.array([1, 3, 3, 6, 7], dtype=in_dtype)
                scores = jnp.array([1, 2, 3, 4], dtype=in_dtype)
                rel = jnp.array([3, 1, 2, 0], dtype=in_dtype)
                cost = jnp.array([[0, 2], [2, 0]], dtype=in_dtype)
            else:
                a = jnp.array([1.0, 2.0, 4.0, 5.0, 8.0], dtype=in_dtype)
                b = jnp.array([1.2, 2.5, 3.8, 5.5, 7.6], dtype=in_dtype)
                scores = jnp.array([0.1, 0.3, 0.7, 0.9], dtype=in_dtype)
                rel = jnp.array([3.0, 1.0, 2.0, 0.0], dtype=in_dtype)
                cost = jnp.array([[0.1, 1.2], [1.2, 0.1]], dtype=in_dtype)

            expected = working_float_dtype(a, b)
            mask = jnp.array([True, True, True, True, False], dtype=jnp.bool_)
            y_bin = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
            sel_bool = jnp.array([False, True, False, True], dtype=jnp.bool_)

            for out in (
                weighted_mean(a, mask),
                r_squared_adjusted(a, b, num_predictors=1, mask=mask),
                pearson_correlation(a, b),
                pearson_correlation(a, b, mask=mask),
                kendall_tau(a, b, mask=mask),
                roc_auc(scores, y_bin),
                average_precision(scores, y_bin),
                ndcg(scores, rel),
                sinkhorn_plan(cost).plan,
                unbalanced_sinkhorn_plan(cost),
            ):
                assert jnp.all(jnp.isfinite(out))
                assert out.dtype == expected

            fdp = false_discovery_proportion(sel_bool, y_bin)
            epow = empirical_power(sel_bool, y_bin)
            assert jnp.isfinite(fdp)
            assert fdp.dtype == working_float_dtype(sel_bool, y_bin)
            assert jnp.isfinite(epow)
            assert epow.dtype == working_float_dtype(sel_bool, y_bin)

            if in_dtype in (jnp.float32, jnp.bfloat16, jnp.float16):
                probs_2d = jnp.stack(
                    [jnp.ones_like(scores) - scores, scores],
                    axis=-1,
                )
                cece = classwise_ece(probs_2d, y_bin, num_bins=4)
                assert jnp.isfinite(cece)
                assert cece.dtype == working_float_dtype(probs_2d, y_bin)

            if enable_x64:
                scores64 = jnp.array([0.1, 0.3, 0.7, 0.9], dtype=jnp.float64)
                rel64 = jnp.array([3.0, 1.0, 2.0, 0.0], dtype=jnp.float64)
                out_ndcg64 = ndcg(scores64, rel64)
                assert jnp.isfinite(out_ndcg64)
                assert out_ndcg64.dtype == jnp.float64
                a64 = jnp.array([1.0, 2.0, 4.0, 5.0, 8.0], dtype=jnp.float64)
                b64 = jnp.array([1.2, 2.5, 3.8, 5.5, 7.6], dtype=jnp.float64)
                for out64 in (
                    pearson_correlation(a64, b64, mask=mask),
                    kendall_tau(a64, b64, mask=mask),
                ):
                    assert jnp.isfinite(out64)
                    assert out64.dtype == jnp.float64


class TestPromoteWorkingFloat:
    """Direct unit tests for ``_promote_working_float`` under ``jax.enable_x64(True)``."""

    @pytest.mark.parametrize(
        ("in_dtype", "expected_dtype"),
        [
            (jnp.float64, jnp.float64),
            (jnp.float32, jnp.float32),
            (jnp.float16, jnp.float32),
            (jnp.bfloat16, jnp.float32),
            (jnp.int8, jnp.float32),
            (jnp.int32, jnp.float32),
            (jnp.int64, jnp.float32),
            (jnp.bool_, jnp.float32),
        ],
        ids=["float64", "float32", "float16", "bfloat16", "int8", "int32", "int64", "bool"],
    )
    def test_single_input_dtype_under_x64(
        self, in_dtype: jnp.dtype, expected_dtype: jnp.dtype
    ) -> None:
        """Only ``float64`` stays ``float64``; narrow floats, ints, and bools give ``float32``."""
        with jax.enable_x64(True):
            arr = jnp.array([0, 1], dtype=in_dtype)
            (promoted,) = _promote_working_float(arr)
        assert promoted.dtype == expected_dtype

    @pytest.mark.parametrize(
        ("dtype_a", "dtype_b", "expected_dtype"),
        [
            (jnp.float64, jnp.int32, jnp.float64),
            (jnp.float64, jnp.float32, jnp.float64),
            (jnp.float32, jnp.int64, jnp.float32),
            (jnp.int32, jnp.bool_, jnp.float32),
            (jnp.float16, jnp.int64, jnp.float32),
        ],
        ids=[
            "float64+int32",
            "float64+float32",
            "float32+int64",
            "int32+bool",
            "float16+int64",
        ],
    )
    def test_mixed_input_dtypes_under_x64(
        self, dtype_a: jnp.dtype, dtype_b: jnp.dtype, expected_dtype: jnp.dtype
    ) -> None:
        """Mixed inputs promote to ``float64`` only when an input is ``float64``."""
        with jax.enable_x64(True):
            a = jnp.array([0, 1], dtype=dtype_a)
            b = jnp.array([1, 0], dtype=dtype_b)
            pa, pb = _promote_working_float(a, b)
        assert pa.dtype == expected_dtype
        assert pb.dtype == expected_dtype
