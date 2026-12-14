"""Tests for repeatability floor estimation and Baseline Ladder statistical comparison."""

from __future__ import annotations

import math

import numpy as np
import pytest

from calibrax.statistics import (
    estimate_repeatability_floor,
    evaluate_baseline_ladder,
    LadderComparisonReport,
    MIN_EVALUATION_SAMPLES,
    RepeatabilitySummary,
)


class TestEstimateRepeatabilityFloor:
    """Closed-form ISO 5725 / Kramer repeatability floor tests."""

    def test_closed_form_rms_mad_and_kramer_r2_max(self) -> None:
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([1.3, 1.7, 3.3, 3.7, 5.3])
        # |a - b| = 0.3 for every pair -> sigma_rms = 0.3 / sqrt(2)
        expected_rms = 0.3 / math.sqrt(2.0)
        expected_mad = 0.3 / (math.sqrt(2.0) * 0.6744897501960817)
        targets = np.linspace(4.0, 9.0, 25)
        expected_var = float(np.var(targets, ddof=1))
        expected_r2_max = 1.0 - (expected_rms**2) / expected_var

        summary = estimate_repeatability_floor(a, b, target_values=targets)
        assert isinstance(summary, RepeatabilitySummary)
        assert summary.num_pairs == 5
        assert summary.sigma_rep_rms == pytest.approx(expected_rms, rel=1e-12)
        assert summary.sigma_rep_mad == pytest.approx(expected_mad, rel=1e-12)
        assert summary.target_variance == pytest.approx(expected_var, rel=1e-12)
        assert summary.kramer_r2_max == pytest.approx(expected_r2_max, rel=1e-12)

    def test_withholds_kramer_r2_max_below_sample_floor_or_zero_variance(self) -> None:
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1.2, 1.8, 3.2])

        no_targets = estimate_repeatability_floor(a, b)
        assert no_targets.target_variance is None
        assert no_targets.kramer_r2_max is None

        too_few = estimate_repeatability_floor(a, b, target_values=np.linspace(0.0, 1.0, 10))
        assert MIN_EVALUATION_SAMPLES == 20
        assert too_few.target_variance is not None
        assert too_few.kramer_r2_max is None

        singleton = estimate_repeatability_floor(a, b, target_values=np.array([1.0]))
        assert singleton.target_variance is None
        assert singleton.kramer_r2_max is None

        constant = estimate_repeatability_floor(a, b, target_values=np.ones(25))
        assert constant.target_variance == 0.0
        assert constant.kramer_r2_max is None

        huge_noise = estimate_repeatability_floor(
            np.array([0.0, 0.0]),
            np.array([10.0, -10.0]),
            target_values=np.linspace(0.0, 1.0, 25),
        )
        assert huge_noise.kramer_r2_max == 0.0

    def test_rejects_invalid_inputs(self) -> None:
        with pytest.raises(ValueError, match="min_evaluation_samples"):
            estimate_repeatability_floor(np.array([1.0]), np.array([1.0]), min_evaluation_samples=1)
        with pytest.raises(ValueError, match="equal length"):
            estimate_repeatability_floor(np.array([1.0, 2.0]), np.array([1.0]))
        with pytest.raises(ValueError, match="equal length"):
            estimate_repeatability_floor(np.array([]), np.array([]))
        with pytest.raises(ValueError, match="finite"):
            estimate_repeatability_floor(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
        with pytest.raises(ValueError, match="target_values"):
            estimate_repeatability_floor(
                np.array([1.0, 2.0]), np.array([1.0, 2.0]), target_values=np.array([1.0, np.inf])
            )


class TestEvaluateBaselineLadder:
    """Tests for matched-budget Baseline Ladder statistical comparison."""

    def test_ranks_rungs_and_computes_pairwise_nadeau_bengio(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.normal(0.50, 0.02, size=10)
        scores = {
            "rung0_mean": base,
            "rung1_ridge": base + 0.12 + rng.normal(0.0, 0.005, size=10),
            "rung2_mlp": base + 0.25 + rng.normal(0.0, 0.005, size=10),
        }
        rep = estimate_repeatability_floor(
            np.array([1.0, 2.0, 3.0]),
            np.array([1.1, 1.9, 3.1]),
            target_values=np.linspace(0.0, 3.0, 25),
        )
        report = evaluate_baseline_ladder(
            scores,
            n_folds=10,
            higher_is_better=True,
            alpha=0.05,
            rope=0.01,
            repeatability_summary=rep,
        )
        assert isinstance(report, LadderComparisonReport)
        assert report.model_names == ("rung0_mean", "rung1_ridge", "rung2_mlp")
        assert report.repeatability_summary is rep
        assert report.mean_scores["rung2_mlp"] > report.mean_scores["rung1_ridge"]
        assert report.mean_scores["rung1_ridge"] > report.mean_scores["rung0_mean"]
        assert set(report.pairwise_nadeau_bengio.keys()) == {
            ("rung1_ridge", "rung0_mean"),
            ("rung2_mlp", "rung0_mean"),
            ("rung2_mlp", "rung1_ridge"),
        }
        assert report.pairwise_nadeau_bengio[("rung2_mlp", "rung0_mean")].p_value < 0.01
        assert report.tukey_result.top_tier == ("rung2_mlp",)
        assert report.tukey_result.rank_order == ("rung2_mlp", "rung1_ridge", "rung0_mean")

    def test_rejects_invalid_cv_matrices(self) -> None:
        with pytest.raises(ValueError, match="at least 2 models"):
            evaluate_baseline_ladder({"only_one": np.array([1.0, 2.0])})
        with pytest.raises(ValueError, match="finite 1D"):
            evaluate_baseline_ladder({"a": np.array([1.0]), "b": np.array([2.0])})
        with pytest.raises(ValueError, match="finite 1D"):
            evaluate_baseline_ladder({"a": np.array([1.0, np.nan]), "b": np.array([1.0, 2.0])})
        with pytest.raises(ValueError, match="expected 3"):
            evaluate_baseline_ladder({"a": np.array([1.0, 2.0, 3.0]), "b": np.array([1.0, 2.0])})
