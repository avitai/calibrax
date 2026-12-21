"""Stateful metrics: Tier 1-2 base classes and device-side streaming accumulators."""

from calibrax.metrics.stateful._accumulation import MeanAccumulator
from calibrax.metrics.stateful._base import FrozenBackboneMetric, LearnedMetric
from calibrax.metrics.stateful._streaming import (
    covariance_from_batch,
    covariance_summary,
    CovarianceState,
    merge_covariance,
    merge_moments,
    moments_from_batch,
    moments_summary,
    MomentsState,
    StreamingCovariance,
    StreamingMoments,
    tree_merge_covariance,
    tree_merge_moments,
)


__all__ = [
    "CovarianceState",
    "FrozenBackboneMetric",
    "LearnedMetric",
    "MeanAccumulator",
    "MomentsState",
    "StreamingCovariance",
    "StreamingMoments",
    "covariance_from_batch",
    "covariance_summary",
    "merge_covariance",
    "merge_moments",
    "moments_from_batch",
    "moments_summary",
    "tree_merge_covariance",
    "tree_merge_moments",
]
