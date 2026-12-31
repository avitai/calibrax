"""Registrations of the built-in ``generative`` metrics."""

from __future__ import annotations

from calibrax.core.models import MetricDirection
from calibrax.metrics._registrations._spec import _BuiltinMetricSpec, _register_specs
from calibrax.metrics._registry import MetricRegistry
from calibrax.metrics._types import MetricProperties, MetricSignature
from calibrax.metrics.functional.generative import (
    dcr_share,
    density_weighted_precision,
    density_weighted_recall,
    distance_to_closest_record,
    frechet_feature_distance,
    inception_score,
    manifold_precision,
    manifold_recall,
    memorization_rate,
)
from calibrax.metrics.functional.statistical import correlation_preservation


def register() -> None:
    """Register the sample-based generative-model metrics."""
    registry = MetricRegistry()
    counting_affine = MetricProperties(
        is_differentiable=False,
        is_jit_compatible=True,
        invariances=("scale", "translation"),
    )
    smooth = MetricProperties(is_differentiable=True, is_jit_compatible=True)
    smooth_affine = MetricProperties(
        is_differentiable=True,
        is_jit_compatible=True,
        invariances=("scale", "translation"),
    )
    builtins = [
        _BuiltinMetricSpec(
            "frechet_feature_distance",
            frechet_feature_distance,
            "Frechet distance between the Gaussians fitted to real and generated features (FID core)",
            MetricDirection.LOWER,
            MetricProperties(
                is_symmetric=True,
                is_differentiable=True,
                is_jit_compatible=True,
                invariances=("translation",),
            ),
            signature=MetricSignature.SAMPLES,
            domain="generative",
        ),
        _BuiltinMetricSpec(
            "inception_score",
            inception_score,
            "exp of the mean KL between conditional and marginal class probabilities",
            MetricDirection.HIGHER,
            smooth,
            signature=MetricSignature.SINGLE_INPUT,
            domain="generative",
        ),
        _BuiltinMetricSpec(
            "correlation_preservation",
            correlation_preservation,
            "Mean pair-level correlation similarity 1 - |r_real - r_gen| / 2 across defined off-diagonal pairs",
            MetricDirection.HIGHER,
            smooth_affine,
            signature=MetricSignature.SAMPLES,
            domain="generative",
        ),
        _BuiltinMetricSpec(
            "manifold_precision",
            manifold_precision,
            "Fraction of generated samples inside the real k-NN manifold",
            MetricDirection.HIGHER,
            counting_affine,
            signature=MetricSignature.SAMPLES,
            domain="generative",
        ),
        _BuiltinMetricSpec(
            "manifold_recall",
            manifold_recall,
            "Fraction of real samples inside the generated k-NN manifold",
            MetricDirection.HIGHER,
            counting_affine,
            signature=MetricSignature.SAMPLES,
            domain="generative",
        ),
        _BuiltinMetricSpec(
            "density_weighted_precision",
            density_weighted_precision,
            "Manifold precision weighted by real-manifold density",
            MetricDirection.HIGHER,
            # First argument (`real`) is the density-weighted manifold, so grad w.r.t.
            # `real` is finite and non-zero via the manifold-radii density weights.
            smooth_affine,
            signature=MetricSignature.SAMPLES,
            domain="generative",
        ),
        _BuiltinMetricSpec(
            "density_weighted_recall",
            density_weighted_recall,
            "Manifold recall weighted by generated-manifold density",
            MetricDirection.HIGHER,
            # First argument (`real`) is the query set, which enters only indicator counts.
            counting_affine,
            signature=MetricSignature.SAMPLES,
            domain="generative",
        ),
        _BuiltinMetricSpec(
            "distance_to_closest_record",
            distance_to_closest_record,
            "Mean record-level normalised closest-record distance in [0, 1]",
            MetricDirection.HIGHER,
            smooth_affine,
            signature=MetricSignature.SAMPLES,
            domain="generative",
        ),
        _BuiltinMetricSpec(
            "dcr_share",
            dcr_share,
            "Share of generated records closer to training than to holdout under training ranges",
            MetricDirection.INFO,
            counting_affine,
            signature=MetricSignature.CUSTOM,
            domain="generative",
        ),
        _BuiltinMetricSpec(
            "memorization_rate",
            memorization_rate,
            "Fraction of generated records identical to a real record across all columns",
            MetricDirection.LOWER,
            counting_affine,
            signature=MetricSignature.SAMPLES,
            domain="generative",
        ),
    ]
    _register_specs(registry, builtins)
