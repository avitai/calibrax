"""Registrations of the built-in ``uncertainty`` metrics."""

from __future__ import annotations

from calibrax.core.models import MetricDirection
from calibrax.metrics._registrations._spec import _BuiltinMetricSpec, _register_specs
from calibrax.metrics._registry import MetricRegistry
from calibrax.metrics._types import MetricProperties, MetricSignature
from calibrax.metrics.functional.uncertainty import (
    anees,
    area_under_risk_coverage,
    excess_aurc,
    gaussian_nll,
    interval_score,
    interval_violation_rate,
    mpiw,
    non_credibility_index,
    picp,
    regression_calibration_error,
)


def register() -> None:
    """Register the scalar uncertainty-quantification metrics.

    Note: predictive_entropy and ensemble_mutual_information are per-sample,
    winkler_score is interval_score under its older name, and
    chi2_confidence_interval and risk_coverage_curve return pairs; none is registered.
    """
    registry = MetricRegistry()
    differentiable = MetricProperties(is_differentiable=True, is_jit_compatible=True)
    counting = MetricProperties(is_differentiable=False, is_jit_compatible=True)
    counting_affine = MetricProperties(
        is_differentiable=False,
        is_jit_compatible=True,
        invariances=("scale", "translation"),
    )
    builtins = [
        _BuiltinMetricSpec(
            "picp",
            picp,
            "Prediction interval coverage probability",
            MetricDirection.INFO,
            counting_affine,
            signature=MetricSignature.CUSTOM,
            domain="uncertainty",
        ),
        _BuiltinMetricSpec(
            "mpiw",
            mpiw,
            "Mean prediction interval width",
            MetricDirection.LOWER,
            MetricProperties(
                is_differentiable=True,
                is_jit_compatible=True,
                invariances=("translation",),
            ),
            signature=MetricSignature.CUSTOM,
            domain="uncertainty",
        ),
        _BuiltinMetricSpec(
            "interval_score",
            interval_score,
            "Interval (Winkler) score of central prediction intervals",
            MetricDirection.LOWER,
            MetricProperties(
                is_proper=True,
                is_differentiable=True,
                is_jit_compatible=True,
                invariances=("translation",),
            ),
            signature=MetricSignature.CUSTOM,
            domain="uncertainty",
        ),
        _BuiltinMetricSpec(
            "gaussian_nll",
            gaussian_nll,
            "Mean Gaussian negative log-likelihood",
            MetricDirection.LOWER,
            MetricProperties(is_proper=True, is_differentiable=True, is_jit_compatible=True),
            signature=MetricSignature.CUSTOM,
            domain="uncertainty",
        ),
        _BuiltinMetricSpec(
            "regression_calibration_error",
            regression_calibration_error,
            "Quantile calibration error of a Gaussian predictive",
            MetricDirection.LOWER,
            counting,
            signature=MetricSignature.CUSTOM,
            domain="uncertainty",
        ),
        _BuiltinMetricSpec(
            "anees",
            anees,
            "Average normalised estimation error squared",
            MetricDirection.INFO,
            differentiable,
            signature=MetricSignature.CUSTOM,
            domain="uncertainty",
        ),
        _BuiltinMetricSpec(
            "non_credibility_index",
            non_credibility_index,
            "Non-credibility index in decibels",
            MetricDirection.INFO,
            MetricProperties(
                is_differentiable=True, is_jit_compatible=True, invariances=("scale",)
            ),
            signature=MetricSignature.CUSTOM,
            domain="uncertainty",
        ),
        _BuiltinMetricSpec(
            "area_under_risk_coverage",
            area_under_risk_coverage,
            "Area under the tie-invariant risk-coverage curve (AURC)",
            MetricDirection.LOWER,
            counting,
            signature=MetricSignature.CUSTOM,
            domain="uncertainty",
        ),
        _BuiltinMetricSpec(
            "excess_aurc",
            excess_aurc,
            "Excess area under the risk-coverage curve above oracle (E-AURC)",
            MetricDirection.LOWER,
            MetricProperties(
                is_differentiable=False,
                is_jit_compatible=True,
                invariances=("translation",),
            ),
            signature=MetricSignature.CUSTOM,
            domain="uncertainty",
        ),
        _BuiltinMetricSpec(
            "interval_violation_rate",
            interval_violation_rate,
            "Fraction of censored observations whose point prediction violates [lower, upper]",
            MetricDirection.LOWER,
            counting_affine,
            signature=MetricSignature.CUSTOM,
            domain="uncertainty",
        ),
    ]
    _register_specs(registry, builtins)
