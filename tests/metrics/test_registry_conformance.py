"""Every registered metric is what its entry says: its signature, ``jax.jit`` and ``jax.grad``.

``MetricProperties`` promises two capabilities and ``MetricSignature`` a calling convention, and a
promise nothing checks goes stale. Each entry's function is called on inputs its signature
admits (or a fixture below, for inputs the signature cannot describe) and:

- ``is_jit_compatible`` holds exactly when ``jax.jit`` of the call, keyword arguments closed
  over, reproduces the eager value;
- ``is_differentiable`` holds exactly when ``jax.grad`` with respect to the first argument is
  finite and not identically zero;
- a signature other than ``CUSTOM`` is callable as ``fn(*arrays)`` with no keyword.
"""

from __future__ import annotations

import functools
import inspect
import zlib
from collections.abc import Callable, Mapping

import jax
import jax.extend.core
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.math import singular_values
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics import MetricRegistry
from calibrax.metrics._types import MetricEntry, MetricFn, MetricSignature, MetricTier
from calibrax.metrics.functional.distance import mahalanobis_distance
from calibrax.metrics.functional.divergence import sinkhorn_plan, unbalanced_sinkhorn_plan
from calibrax.metrics.functional.generative import frechet_distance, inception_score_per_split
from calibrax.metrics.functional.graph import shortest_path_distance
from calibrax.metrics.functional.image import ms_ssim
from calibrax.metrics.functional.manifold import grassmann_distance
from calibrax.metrics.functional.text import perplexity
from calibrax.metrics.plugins.image import LPIPSMetric


class _Stream:
    """The random stream every input builder draws from; reseeded for each metric."""

    rng = np.random.default_rng(0)


_N = 32
_LABELLED = {"classification", "calibration", "segmentation", "fairness", "ranking"}
_POSITIONAL = {
    MetricSignature.PREDICTIONS_TARGETS: 2,
    MetricSignature.ENSEMBLE_PREDICTIONS_TARGETS: 2,
    MetricSignature.SAMPLES: 2,
    MetricSignature.FEATURES_LABELS: 2,
    MetricSignature.DISTRIBUTIONS: 2,
    MetricSignature.SINGLE_INPUT: 1,
}

Call = tuple[tuple[object, ...], Mapping[str, object]]


def _f32(values: np.ndarray) -> jax.Array:
    return jnp.asarray(values, jnp.float32)


def _probabilities(size: int = _N) -> jax.Array:
    return _f32(_Stream.rng.uniform(0.05, 0.95, size))


def _binary(size: int = _N) -> jax.Array:
    return _f32(_Stream.rng.random(size) > 0.5)


def _spd(dim: int = 3) -> jax.Array:
    base = _Stream.rng.normal(size=(dim, dim))
    return _f32(base @ base.T + dim * np.eye(dim))


def _adjacency(nodes: int = 6) -> jax.Array:
    weights = np.triu(_Stream.rng.uniform(0.2, 1.0, (nodes, nodes)), 1)
    return _f32(weights + weights.T)


def _hyperboloid(dim: int = 2) -> jax.Array:
    spatial = _Stream.rng.normal(size=dim) * 0.5
    return _f32(np.concatenate([[np.sqrt(1.0 + spatial @ spatial)], spatial]))


def _image(size: int = 48) -> jax.Array:
    return _f32(_Stream.rng.uniform(0.0, 1.0, (size, size)))


def _labels(classes: int) -> jax.Array:
    return jnp.asarray(_Stream.rng.integers(0, classes, _N), jnp.int32)


def _covariances(count: int, dim: int = 2) -> jax.Array:
    return jnp.stack([_spd(dim) for _ in range(count)])


def _joint() -> jax.Array:
    table = _Stream.rng.uniform(0.1, 1.0, (4, 3))
    return _f32(table / table.sum())


def _gram() -> jax.Array:
    vectors = _Stream.rng.normal(size=(6, 3))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return _f32(vectors @ vectors.T)


def _ranking(k: int = 5) -> Call:
    return (_f32(_Stream.rng.normal(size=_N)), _binary()), {"k": k}


def _h1_fields() -> tuple[jax.Array, ...]:
    """Prediction and target fields (2 samples, 6 points) and their gradients in 2 dimensions."""
    fields = [_f32(_Stream.rng.normal(size=(2, 6))) for _ in range(2)]
    grads = [_f32(_Stream.rng.normal(size=(2, 6, 2))) for _ in range(2)]
    return (fields[0], fields[1], grads[0], grads[1])


def _probability_pair(size: int = 8) -> tuple[jax.Array, jax.Array]:
    """Two strictly positive discrete probability distributions on the simplex."""
    return (
        jax.nn.softmax(_f32(_Stream.rng.normal(size=size))),
        jax.nn.softmax(_f32(_Stream.rng.normal(size=size))),
    )


def _memorization_pair() -> tuple[jax.Array, jax.Array]:
    """Real and generated tables where 12 of 32 generated rows copy real rows (rate 0.375)."""
    real = _f32(_Stream.rng.normal(size=(_N, 3)))
    fresh = _f32(_Stream.rng.normal(size=(_N - 12, 3)) + 0.5)
    return real, jnp.concatenate([real[:12], fresh], axis=0)


# Inputs a signature cannot describe: arrays of a particular structure, or keyword arguments.
# The clustering agreements are called as the registry calls them: predicted labels first.
FIXTURES: dict[str, Callable[[], Call]] = {
    "adjusted_mutual_information": lambda: (
        (_labels(3), _labels(4)),
        {"num_classes": 4, "num_clusters": 3},
    ),
    "adjusted_rand_index": lambda: (
        (_labels(3), _labels(4)),
        {"num_classes": 4, "num_clusters": 3},
    ),
    "normalized_mutual_information_clustering": lambda: (
        (_labels(3), _labels(4)),
        {"num_classes": 4, "num_clusters": 3},
    ),
    "v_measure": lambda: ((_labels(3), _labels(4)), {"num_classes": 4, "num_clusters": 3}),
    "silhouette_score": lambda: (
        (_f32(_Stream.rng.normal(size=(_N, 2))), _labels(3)),
        {"num_clusters": 3},
    ),
    "calinski_harabasz_score": lambda: (
        (_f32(_Stream.rng.normal(size=(_N, 2))), _labels(3)),
        {"num_clusters": 3},
    ),
    "davies_bouldin_score": lambda: (
        (_f32(_Stream.rng.normal(size=(_N, 2))), _labels(3)),
        {"num_clusters": 3},
    ),
    "balanced_accuracy": lambda: ((_labels(3), _labels(3)), {"num_classes": 3}),
    "cohen_kappa": lambda: ((_labels(3), _labels(3)), {"num_classes": 3}),
    "classwise_ece": lambda: (
        (jax.nn.softmax(_f32(_Stream.rng.normal(size=(_N, 3)))), _labels(3)),
        {"num_classes": 3},
    ),
    "softmax_cross_entropy": lambda: ((_f32(_Stream.rng.normal(size=(_N, 3))), _labels(3)), {}),
    "ranked_probability_score": lambda: (
        (jax.nn.softmax(_f32(_Stream.rng.normal(size=(_N, 4)))), _labels(4)),
        {},
    ),
    "conditional_entropy": lambda: ((_joint(),), {}),
    "mutual_information": lambda: ((_joint(),), {}),
    "normalized_mutual_information": lambda: ((_joint(),), {}),
    "energy_score": lambda: (
        (_f32(_Stream.rng.normal(size=(8, 5, 2))), _f32(_Stream.rng.normal(size=(8, 2)))),
        {},
    ),
    "variogram_score": lambda: (
        (_f32(_Stream.rng.normal(size=(8, 5, 3))), _f32(_Stream.rng.normal(size=(8, 3)))),
        {},
    ),
    "ensemble_ranked_probability_score": lambda: (
        (_f32(_Stream.rng.normal(size=(_N, 6))), _f32(_Stream.rng.normal(size=_N))),
        {"thresholds": jnp.array([-0.5, 0.0, 0.5])},
    ),
    "threshold_weighted_crps": lambda: (
        (_f32(_Stream.rng.normal(size=(_N, 6))), _f32(_Stream.rng.normal(size=_N))),
        {"lower": 0.0},
    ),
    "graph_edit_distance_approx": lambda: ((_adjacency(), _adjacency()), {}),
    "spectral_distance": lambda: ((_adjacency(), _adjacency()), {}),
    "resistance_distance": lambda: ((_adjacency(),), {}),
    "shortest_path_distance": lambda: ((_adjacency(),), {}),
    "hit_rate": _ranking,
    "ndcg_at_k": _ranking,
    "precision_at_k": _ranking,
    "recall_at_k": _ranking,
    "coverage": lambda: ((jnp.asarray(_Stream.rng.integers(0, 20, 10)),), {"catalog_size": 20}),
    "ssim": lambda: ((_image(), _image()), {}),
    "seismic_velocity_ssim_misfit": lambda: ((_image(64), _image(64)), {}),
    "ms_ssim": lambda: ((_image(96), _image(96)), {"power_factors": (0.5, 0.5)}),
    "r_squared_adjusted": lambda: (
        (_f32(_Stream.rng.normal(size=_N)), _f32(_Stream.rng.normal(size=_N))),
        {"num_predictors": 2},
    ),
    "randers_distance": lambda: (
        (_f32(_Stream.rng.normal(size=3)), _f32(_Stream.rng.normal(size=3))),
        {"direction": jnp.array([1.0, 0.0, 0.0]), "magnitude": 0.5},
    ),
    "spd_affine_invariant_distance": lambda: ((_spd(), _spd()), {}),
    "spd_log_euclidean_distance": lambda: ((_spd(), _spd()), {}),
    "grassmann_distance": lambda: (
        (
            _f32(np.linalg.qr(_Stream.rng.normal(size=(5, 2)))[0]),
            _f32(np.linalg.qr(_Stream.rng.normal(size=(5, 2)))[0]),
        ),
        {},
    ),
    "stiefel_distance": lambda: (
        (
            _f32(np.linalg.qr(_Stream.rng.normal(size=(5, 2)))[0]),
            _f32(np.linalg.qr(_Stream.rng.normal(size=(5, 2)))[0]),
        ),
        {},
    ),
    "ultrahyperbolic_distance": lambda: ((_hyperboloid(), _hyperboloid()), {"signature": (1, 2)}),
    # A field and its gradient for prediction and target: (samples, points) and (..., dims).
    "h1_error": lambda: (_h1_fields(), {}),
    "relative_h1_error": lambda: (_h1_fields(), {}),
    # Points on the hyperboloid and inside the unit ball: the models these distances are defined on.
    "lorentz_distance": lambda: ((_hyperboloid(), _hyperboloid()), {}),
    "poincare_distance": lambda: (
        (_f32(_Stream.rng.uniform(-0.4, 0.4, 3)), _f32(_Stream.rng.uniform(-0.4, 0.4, 3))),
        {},
    ),
    # A similarity matrix: the Gram matrix of unit vectors.
    "vendi_score": lambda: ((_gram(),), {}),
    "anees": lambda: (
        (
            _f32(_Stream.rng.normal(size=(8, 2))),
            _covariances(8),
            _f32(_Stream.rng.normal(size=(8, 2))),
        ),
        {},
    ),
    "non_credibility_index": lambda: (
        (
            _f32(_Stream.rng.normal(size=(8, 2))),
            _covariances(8),
            _f32(_Stream.rng.normal(size=(8, 2))),
            _covariances(8),
        ),
        {},
    ),
    "bleu": lambda: (("the cat sat on the mat", ["the cat is on the mat"]), {}),
    "rouge_l": lambda: (("the cat sat on the mat", "the cat is on the mat"), {}),
    "rouge_n": lambda: (("the cat sat on the mat", "the cat is on the mat"), {}),
    "distinct_n": lambda: ((["the", "cat", "the", "mat"],), {}),
    "perplexity": lambda: ((_f32(-_Stream.rng.uniform(0.1, 3.0, _N)),), {}),
    "bregman_divergence": lambda: (
        (_probabilities(8), _probabilities(8)),
        {"generator": lambda u: jnp.sum(u * jnp.log(u))},
    ),
    "chi_squared_divergence": lambda: (_probability_pair(), {}),
    "f_divergence": lambda: (
        _probability_pair(),
        {"generator": lambda u: u * jnp.log(u)},
    ),
    "kl_divergence": lambda: (_probability_pair(), {}),
    "reverse_kl_divergence": lambda: (_probability_pair(), {}),
    "js_divergence": lambda: (_probability_pair(), {}),
    "memorization_rate": lambda: (_memorization_pair(), {}),
    "gaussian_nll": lambda: (
        (
            _f32(_Stream.rng.normal(size=_N)),
            _f32(_Stream.rng.uniform(0.5, 2.0, _N)),
            _f32(_Stream.rng.normal(size=_N)),
        ),
        {},
    ),
    "regression_calibration_error": lambda: (
        (
            _f32(_Stream.rng.normal(size=_N)),
            _f32(_Stream.rng.uniform(0.5, 2.0, _N)),
            _f32(_Stream.rng.normal(size=_N)),
        ),
        {"quantile_levels": jnp.array([0.1, 0.5, 0.9])},
    ),
    "interval_score": lambda: (
        (
            _f32(_Stream.rng.normal(size=_N)) - 1.0,
            _f32(_Stream.rng.normal(size=_N)) + 1.0,
            _f32(_Stream.rng.normal(size=_N)),
        ),
        {"alpha": 0.1},
    ),
    "picp": lambda: (
        (
            _f32(_Stream.rng.normal(size=_N)) - 1.0,
            _f32(_Stream.rng.normal(size=_N)) + 1.0,
            _f32(_Stream.rng.normal(size=_N)),
        ),
        {},
    ),
    "mpiw": lambda: (
        (_f32(_Stream.rng.normal(size=_N)) - 1.0, _f32(_Stream.rng.normal(size=_N)) + 1.0),
        {},
    ),
    "demographic_parity_ratio": lambda: ((_probabilities(), _labels(3)), {"num_groups": 3}),
    "disparate_impact_ratio": lambda: ((_probabilities(), _labels(3)), {"num_groups": 3}),
    "equalized_odds_difference": lambda: (
        (_probabilities(), _binary(), _labels(3)),
        {"num_groups": 3},
    ),
    "equal_opportunity_difference": lambda: (
        (_probabilities(), _binary(), _labels(3)),
        {"num_groups": 3},
    ),
    "sequential_discovery_nauc": lambda: (
        (jnp.cumsum(_binary(16)),),
        {"total_actives": 8},
    ),
    "sequential_shortfall": lambda: (
        (jnp.cumsum(_binary(16)),),
        {"oracle_cumulative_hits": jnp.minimum(jnp.arange(1, 17, dtype=jnp.float32), 8.0)},
    ),
    "uno_c_index": lambda: (
        (
            _f32(_Stream.rng.normal(size=_N)),
            _f32(_Stream.rng.uniform(0.5, 10.0, _N)),
            _binary(_N),
        ),
        {},
    ),
    "false_discovery_proportion": lambda: ((_binary(_N), _binary(_N)), {}),
    "empirical_power": lambda: ((_binary(_N), _binary(_N)), {}),
    "macro_relative_absolute_error": lambda: (
        (_f32(_Stream.rng.normal(size=(_N, 3))), _f32(_Stream.rng.normal(size=(_N, 3)))),
        {},
    ),
    "average_fold_error": lambda: (
        (_f32(_Stream.rng.uniform(0.5, 5.0, _N)), _f32(_Stream.rng.uniform(0.5, 5.0, _N))),
        {},
    ),
    "geometric_mean_fold_error": lambda: (
        (_f32(_Stream.rng.uniform(0.5, 5.0, _N)), _f32(_Stream.rng.uniform(0.5, 5.0, _N))),
        {},
    ),
    "within_fold_fraction": lambda: (
        (_f32(_Stream.rng.uniform(0.5, 5.0, _N)), _f32(_Stream.rng.uniform(0.5, 5.0, _N))),
        {"fold": 2.0},
    ),
    "area_under_risk_coverage": lambda: (
        (_probabilities(), _f32(_Stream.rng.uniform(0.0, 2.0, _N))),
        {},
    ),
    "excess_aurc": lambda: (
        (_probabilities(), _f32(_Stream.rng.uniform(0.0, 2.0, _N))),
        {},
    ),
    "interval_violation_rate": lambda: (
        (
            _f32(_Stream.rng.normal(size=_N)),
            lo := _f32(_Stream.rng.normal(size=_N)),
            lo + _f32(_Stream.rng.uniform(0.5, 2.5, _N)),
        ),
        {},
    ),
    "exceedance_calibration": lambda: (
        (
            _probabilities(),
            lo := _f32(_Stream.rng.normal(size=_N)),
            lo + _f32(_Stream.rng.uniform(0.0, 1.5, _N)),
        ),
        {"threshold": 0.0, "num_bins": 5},
    ),
    "dcr_share": lambda: (
        (
            _f32(_Stream.rng.normal(size=(_N, 3))),
            _f32(_Stream.rng.normal(size=(_N, 3)) + 0.25),
            _f32(_Stream.rng.normal(size=(_N, 3)) + 0.5),
        ),
        {},
    ),
    "spectral_convergence": lambda: (
        (_f32(_Stream.rng.normal(size=1024)), _f32(_Stream.rng.normal(size=1024))),
        {},
    ),
    "log_spectral_distance": lambda: (
        (_f32(_Stream.rng.normal(size=1024)), _f32(_Stream.rng.normal(size=1024))),
        {},
    ),
}


def _signature_call(entry: MetricEntry) -> Call:
    """Generic inputs for an entry whose signature describes them."""
    signature = entry.signature
    if signature is MetricSignature.PREDICTIONS_TARGETS:
        targets = _binary() if entry.domain in _LABELLED else _f32(_Stream.rng.normal(size=_N))
        return (_probabilities(), targets), {}
    if signature is MetricSignature.ENSEMBLE_PREDICTIONS_TARGETS:
        return (_f32(_Stream.rng.normal(size=(_N, 8))), _f32(_Stream.rng.normal(size=_N))), {}
    if signature is MetricSignature.SAMPLES:
        return (
            _f32(_Stream.rng.normal(size=(_N, 3))),
            _f32(_Stream.rng.normal(size=(_N, 3)) + 0.5),
        ), {}
    if signature is MetricSignature.DISTRIBUTIONS:
        return (
            jax.nn.softmax(_f32(_Stream.rng.normal(size=16))),
            jax.nn.softmax(_f32(_Stream.rng.normal(size=16))),
        ), {}
    if signature is MetricSignature.SINGLE_INPUT:
        return (_probabilities(),), {}
    msg = f"{entry.name}: a {signature.value} entry needs a fixture"
    raise LookupError(msg)


def _entries() -> list[MetricEntry]:
    registry = MetricRegistry()
    return sorted(
        (entry for tier in MetricTier for entry in registry.list_by_tier(tier) if entry.fn),
        key=lambda entry: entry.name,
    )


ENTRIES = _entries()
IDS = [entry.name for entry in ENTRIES]


def _call(entry: MetricEntry) -> Call:
    """The entry's inputs, drawn from a stream seeded by its name: the same whatever runs first."""
    _Stream.rng = np.random.default_rng(zlib.crc32(entry.name.encode()))
    return FIXTURES[entry.name]() if entry.name in FIXTURES else _signature_call(entry)


def _fn(entry: MetricEntry) -> MetricFn:
    assert entry.fn is not None
    return entry.fn


def _close(a: object, b: object) -> bool:
    left = jnp.asarray(a, jnp.float32)
    right = jnp.asarray(b, jnp.float32)
    return bool(jnp.allclose(left, right, rtol=1e-4, atol=1e-5, equal_nan=True))


def test_every_registered_metric_is_covered() -> None:
    assert len(ENTRIES) == 179
    stale = sorted(set(FIXTURES) - set(IDS))
    assert stale == [], f"fixtures for unregistered metrics: {stale}"


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_the_signature_matches_the_function(entry: MetricEntry) -> None:
    if entry.signature is MetricSignature.CUSTOM:
        return
    parameters = inspect.signature(_fn(entry)).parameters.values()
    required = [p for p in parameters if p.default is inspect.Parameter.empty]
    positional = [p for p in required if p.kind is not inspect.Parameter.KEYWORD_ONLY]
    keyword = [p.name for p in required if p.kind is inspect.Parameter.KEYWORD_ONLY]

    assert keyword == [], f"required keywords {keyword}: a {entry.signature.value} call has none"
    assert len(positional) == _POSITIONAL[entry.signature]


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_jit_compatibility_is_as_declared(entry: MetricEntry) -> None:
    args, kwargs = _call(entry)
    bound = functools.partial(_fn(entry), **kwargs)
    eager = bound(*args)
    try:
        traced_ok = _close(jax.jit(bound)(*args), eager)
    except (TypeError, ValueError, jax.errors.ConcretizationTypeError):
        traced_ok = False

    assert traced_ok is entry.properties.is_jit_compatible


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_differentiability_is_as_declared(entry: MetricEntry) -> None:
    args, kwargs = _call(entry)
    bound = functools.partial(_fn(entry), **kwargs)
    first, rest = args[0], args[1:]
    try:
        gradient = jax.grad(lambda x: jnp.sum(jnp.asarray(bound(x, *rest), jnp.float32)))(first)
        informative = bool(jnp.all(jnp.isfinite(gradient))) and bool(jnp.any(gradient != 0))
    except (TypeError, ValueError, jax.errors.ConcretizationTypeError):
        informative = False

    assert informative is entry.properties.is_differentiable


# Metrics that keep their float64 conformance value under scaling only because of discrete/binary
# labels, ranking indicators, unweighted adjacency presence, or an explicit definition floor.
_NOT_SCALE_INVARIANT: dict[str, str] = {
    "dice_coefficient": "binary segmentation masks {0, 1}",
    "empirical_power": "binary hypothesis-test indicators {0, 1}",
    "enrichment_factor": "ranking scores with binary relevance labels",
    "f1_score": "binary classification predictions thresholded at 0.5",
    "false_discovery_proportion": "binary hypothesis-test indicators {0, 1}",
    "hamming_distance": "discrete label equality",
    "iou": "binary segmentation masks {0, 1}",
    "jaccard_distance": "binary set indicator inputs {0, 1}",
    "mape": "fixed _EPSILON denominator floor is part of the definition",
    "matthews_corrcoef": "binary classification predictions thresholded at 0.5",
    "mel_cepstral_distortion": "fixed _EPSILON log-spectrum and sqrt floor is part of the definition",
    "ndcg": "ranking scores with binary relevance labels",
    "ndcg_at_k": "ranking scores with binary relevance labels",
    "precision": "binary classification predictions thresholded at 0.5",
    "recall": "binary classification predictions thresholded at 0.5",
    "recall_at_k": "ranking scores with binary relevance labels",
    "sensitivity": "binary classification predictions thresholded at 0.5",
    "shortest_path_distance": "unweighted graph adjacency presence (adj > 0)",
}

# Metrics that keep their float64 conformance value under shifting only because of bounded
# probability/simplex inputs, binary labels, manifold constraints, or graph adjacency presence.
_NOT_TRANSLATION_INVARIANT: dict[str, str] = {
    "accuracy": "binary classification predictions in [0, 1]",
    "adaptive_calibration_error": "probability predictions in [0, 1] and binary outcomes",
    "brier_score": "probability predictions in [0, 1] and binary outcomes",
    "dice_coefficient": "binary segmentation masks {0, 1}",
    "f1_score": "binary classification predictions in [0, 1]",
    "hamming_distance": "discrete label equality",
    "hit_rate": "ranking scores with binary relevance labels",
    "iou": "binary segmentation masks {0, 1}",
    "matthews_corrcoef": "binary classification predictions in [0, 1]",
    "pixel_accuracy": "binary segmentation masks {0, 1}",
    "precision": "binary classification predictions in [0, 1]",
    "psnr": "bounded image pixel range [0, max_val]",
    "recall": "binary classification predictions in [0, 1]",
    "sensitivity": "binary classification predictions in [0, 1]",
    "shortest_path_distance": "unweighted graph adjacency presence (adj > 0)",
    "spectral_distance": "graph adjacency matrices (equal-size shift c cancels only via c*n Laplacian shift)",
    "stiefel_distance": "orthonormal frames on the Stiefel manifold (U^T U = I)",
    "total_variation": "probability distributions on the simplex",
}

_SCALE_FACTORS: tuple[float, ...] = (1e-30, 1e-20, 1e-9, 1.0, 1e9, 1e20, 1e30)
_TRANSLATION_OFFSETS: tuple[float, ...] = (0.0, 1e2, 1e4, 1e5, 1e6)

SCALE_ENTRIES = [entry for entry in ENTRIES if "scale" in entry.properties.invariances]
SCALE_IDS = [entry.name for entry in SCALE_ENTRIES]
TRANSLATION_ENTRIES = [entry for entry in ENTRIES if "translation" in entry.properties.invariances]
TRANSLATION_IDS = [entry.name for entry in TRANSLATION_ENTRIES]


def _is_float_array(value: object) -> bool:
    return isinstance(value, (jax.Array, np.ndarray)) and bool(
        jnp.issubdtype(jnp.asarray(value).dtype, jnp.floating)
    )


def _to_f64(value: object) -> object:
    return jnp.asarray(value, jnp.float64) if _is_float_array(value) else value


def _to_f64_np(value: object) -> object:
    return np.asarray(value, dtype=np.float64) if _is_float_array(value) else value


def _snap_grid_f64(value: object) -> object:
    """Snap floating arrays onto a 1/16 binary grid so float32 offsets are exact."""
    if not _is_float_array(value):
        return value
    return jnp.round(jnp.asarray(value, jnp.float64) * 16.0) / 16.0


def _snap_grid_f64_np(value: object) -> object:
    """Snap floating arrays onto a 1/16 binary grid in NumPy float64."""
    if not _is_float_array(value):
        return value
    return np.round(np.asarray(value, dtype=np.float64) * 16.0) / 16.0


def _float_arg_indices(args: tuple[object, ...]) -> list[int]:
    return [i for i, arg in enumerate(args) if _is_float_array(arg)]


def _derived_condition(
    fn: MetricFn,
    args64: tuple[object, ...],
    kwargs64: Mapping[str, object],
    float_indices: list[int],
    *,
    is_differentiable: bool,
) -> float:
    if not is_differentiable or not float_indices:
        return 1.0

    def _wrapped(*float_args: jax.Array) -> jax.Array:
        rebuilt = list(args64)
        for idx, arr in zip(float_indices, float_args, strict=True):
            rebuilt[idx] = arr
        return jnp.asarray(fn(*rebuilt, **kwargs64), jnp.float64)

    try:
        cond = float(mixed_condition_number(_wrapped, *(args64[i] for i in float_indices)))
    except (TypeError, ValueError, jax.errors.ConcretizationTypeError):
        return 1.0
    return cond if np.isfinite(cond) and cond >= 1.0 else 1.0


def _scale_f64_arg(value: object, factor: float) -> object:
    return value * factor if isinstance(value, jax.Array) else value


def _shift_f64_arg(value: object, shift: float) -> object:
    return value + shift if isinstance(value, jax.Array) else value


def _scale_f64_np_to_f32(value: object, factor: float) -> object:
    if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.floating):
        return jnp.asarray((value * factor).astype(np.float32))
    return value


def _shift_f64_np_to_f32(value: object, offset: float) -> object:
    if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.floating):
        return jnp.asarray((value + offset).astype(np.float32))
    return value


# Metrics whose 1/16-grid translation reference is non-finite (listed explicitly rather than
# silently skipped; none is translation-invariant).
_TRANSLATION_SKIPPED: dict[str, str] = {
    "f_divergence": "1/16 grid breaks probability simplex (small entries round to zero)",
    "kl_divergence": "1/16 grid breaks probability simplex (small entries round to zero)",
    "relative_l2_error": "1/16 grid rounds a near-zero scalar sample target to zero",
    "reverse_kl_divergence": "1/16 grid breaks probability simplex (small entries round to zero)",
}


def _float64_is_scale_invariant(entry: MetricEntry) -> bool:
    args, kwargs = _call(entry)
    fidxs = _float_arg_indices(args)
    if not fidxs:
        return False
    a64 = tuple(_to_f64(a) for a in args)
    kw64 = {k: _to_f64(v) for k, v in kwargs.items()}
    base = jnp.asarray(_fn(entry)(*a64, **kw64), jnp.float64)
    assert bool(jnp.all(jnp.isfinite(base))), (
        f"{entry.name}: non-finite float64 scale reference {base!r}; fix its conformance fixture"
    )
    try:
        for factor in (0.5, 4.0):
            scaled = tuple(
                _scale_f64_arg(a, factor) if i in fidxs else a for i, a in enumerate(a64)
            )
            val = jnp.asarray(_fn(entry)(*scaled, **kw64), jnp.float64)
            if not (
                bool(jnp.all(jnp.isfinite(val)))
                and bool(jnp.allclose(val, base, rtol=1e-5, atol=1e-9))
            ):
                return False
    except (TypeError, ValueError):
        return False
    return True


def _float64_is_translation_invariant(entry: MetricEntry) -> bool | None:
    """Return True/False for translation invariance, or None when the grid reference is non-finite."""
    args, kwargs = _call(entry)
    fidxs = _float_arg_indices(args)
    if not fidxs:
        return False
    g64 = tuple(_snap_grid_f64(a) for a in args)
    kw64 = {k: _to_f64(v) for k, v in kwargs.items()}
    try:
        base = jnp.asarray(_fn(entry)(*g64, **kw64), jnp.float64)
    except (TypeError, ValueError):
        return None
    if not bool(jnp.all(jnp.isfinite(base))):
        return None
    try:
        for shift in (2.0, 8.0):
            shifted = tuple(
                _shift_f64_arg(a, shift) if i in fidxs else a for i, a in enumerate(g64)
            )
            val = jnp.asarray(_fn(entry)(*shifted, **kw64), jnp.float64)
            if not (
                bool(jnp.all(jnp.isfinite(val)))
                and bool(jnp.allclose(val, base, rtol=1e-5, atol=1e-9))
            ):
                return False
    except (TypeError, ValueError):
        return False
    return True


def test_invariance_declarations_are_complete() -> None:
    """Every float64 scale/translation-invariant metric is declared or explicitly excluded."""
    with jax.enable_x64(True):
        f64_scale = {e.name for e in ENTRIES if _float64_is_scale_invariant(e)}
        trans_results = {e.name: _float64_is_translation_invariant(e) for e in ENTRIES}

    f64_trans = {name for name, res in trans_results.items() if res is True}
    skipped_trans = {name for name, res in trans_results.items() if res is None}
    assert skipped_trans == set(_TRANSLATION_SKIPPED), (
        "translation non-finite references do not match _TRANSLATION_SKIPPED: "
        f"unlisted={sorted(skipped_trans - set(_TRANSLATION_SKIPPED))}, "
        f"stale={sorted(set(_TRANSLATION_SKIPPED) - skipped_trans)}"
    )

    declared_scale = set(SCALE_IDS)
    declared_trans = set(TRANSLATION_IDS)
    excluded_scale = set(_NOT_SCALE_INVARIANT)
    excluded_trans = set(_NOT_TRANSLATION_INVARIANT)

    assert declared_scale & excluded_scale == set(), (
        f"both declared and excluded for scale: {sorted(declared_scale & excluded_scale)}"
    )
    assert declared_trans & excluded_trans == set(), (
        f"both declared and excluded for translation: {sorted(declared_trans & excluded_trans)}"
    )
    assert declared_scale - f64_scale == set(), (
        f"declared scale-invariant but not invariant in float64: {sorted(declared_scale - f64_scale)}"
    )
    assert declared_trans - f64_trans == set(), (
        "declared translation-invariant but not invariant in float64: "
        f"{sorted(declared_trans - f64_trans)}"
    )
    assert f64_scale - (declared_scale | excluded_scale) == set(), (
        "scale-invariant in float64 but neither declared nor excluded: "
        f"{sorted(f64_scale - (declared_scale | excluded_scale))}"
    )
    assert f64_trans - (declared_trans | excluded_trans) == set(), (
        "translation-invariant in float64 but neither declared nor excluded: "
        f"{sorted(f64_trans - (declared_trans | excluded_trans))}"
    )
    assert excluded_scale - f64_scale == set(), (
        f"stale _NOT_SCALE_INVARIANT entries: {sorted(excluded_scale - f64_scale)}"
    )
    assert excluded_trans - f64_trans == set(), (
        f"stale _NOT_TRANSLATION_INVARIANT entries: {sorted(excluded_trans - f64_trans)}"
    )


@pytest.mark.parametrize("entry", SCALE_ENTRIES, ids=SCALE_IDS)
def test_scale_invariance_holds_in_float32(entry: MetricEntry) -> None:
    """Every metric declaring ``scale`` invariance holds across 1e-30..1e30 in float32."""
    args, kwargs = _call(entry)
    fidxs = _float_arg_indices(args)
    bound = functools.partial(_fn(entry), **kwargs)
    args64_np = tuple(_to_f64_np(a) for a in args)
    with jax.enable_x64(True):
        a64 = tuple(_to_f64(a) for a in args)
        kw64 = {k: _to_f64(v) for k, v in kwargs.items()}
        ref = np.asarray(_fn(entry)(*a64, **kw64), dtype=np.float64)
        cond = _derived_condition(
            _fn(entry), a64, kw64, fidxs, is_differentiable=entry.properties.is_differentiable
        )
    jitted = jax.jit(bound) if entry.properties.is_jit_compatible else None
    for factor in _SCALE_FACTORS:
        scaled = tuple(
            _scale_f64_np_to_f32(a, factor) if i in fidxs else a for i, a in enumerate(args64_np)
        )
        got_eager = jnp.asarray(bound(*scaled), jnp.float32)
        assert_forward_error(
            got_eager, ref, condition=cond, what=f"{entry.name} eager scale={factor}"
        )
        if jitted is not None:
            got_jit = jnp.asarray(jitted(*scaled), jnp.float32)
            assert_forward_error(
                got_jit, ref, condition=cond, what=f"{entry.name} jit scale={factor}"
            )


# Registered metrics whose output scales linearly with their floating-point inputs
# (f(c * x) = c * f(x) for c > 0) and must hold across 1e-30..1e30 in float32.
_SCALE_HOMOGENEOUS: tuple[str, ...] = (
    "almost_fair_crps",
    "chamfer_distance",
    "chebyshev_distance",
    "crps",
    "directed_hausdorff",
    "earth_movers_distance",
    "earth_movers_distance_1d",
    "energy_distance",
    "energy_score",
    "euclidean_distance",
    "fair_crps",
    "h1_error",
    "hausdorff_distance",
    "interval_score",
    "mae",
    "mahalanobis_distance",
    "manhattan_distance",
    "max_error",
    "mean_error",
    "minkowski_distance",
    "mpiw",
    "quantile_loss",
    "randers_distance",
    "rmsd",
    "rmse",
    "sliced_wasserstein",
    "spectral_distance",
    "stiefel_distance",
    "variogram_score",
    "wasserstein_1d",
)

# Metrics that satisfy f(c * x) = c * f(x) on the conformance fixture only because of simplex
# probability domains, bounded calibration/classification inputs, covariance scaling, or a zero
# threshold kwarg.
_NOT_SCALE_HOMOGENEOUS: dict[str, str] = {
    "adaptive_calibration_error": "probability predictions in [0, 1] and binary outcomes",
    "anees": "scales only when mean error and covariance matrix are scaled together",
    "area_under_risk_coverage": "confidence probabilities in [0, 1] with non-negative risk",
    "bregman_divergence": "discrete probability distributions on the simplex",
    "chi_squared_divergence": "discrete probability distributions on the simplex (must sum to 1)",
    "conditional_entropy": "joint probability table on the simplex (must sum to 1)",
    "excess_aurc": "confidence probabilities in [0, 1] with non-negative risk",
    "f_divergence": "discrete probability distributions on the simplex (must sum to 1)",
    "js_divergence": "discrete probability distributions on the simplex (must sum to 1)",
    "kl_divergence": "discrete probability distributions on the simplex (must sum to 1)",
    "precision_at_k": "ranking scores with binary relevance labels",
    "reverse_kl_divergence": "discrete probability distributions on the simplex (must sum to 1)",
    "sequential_discovery_nauc": "cumulative binary hit counts",
    "threshold_weighted_crps": "only homogeneous when threshold lower == 0.0",
    "total_variation": "discrete probability distributions on the simplex (must sum to 1)",
}

SCALE_HOMOGENEOUS_ENTRIES = [entry for entry in ENTRIES if entry.name in _SCALE_HOMOGENEOUS]
SCALE_HOMOGENEOUS_IDS = [entry.name for entry in SCALE_HOMOGENEOUS_ENTRIES]


def _float64_is_scale_homogeneous(entry: MetricEntry) -> bool:
    """Return True when f(c * x) == c * f(x) holds in float64 across c in (1e-3, 4.0)."""
    args, kwargs = _call(entry)
    fidxs = _float_arg_indices(args)
    if not fidxs:
        return False
    a64 = tuple(_to_f64(a) for a in args)
    kw64 = {k: _to_f64(v) for k, v in kwargs.items()}
    base = jnp.asarray(_fn(entry)(*a64, **kw64), jnp.float64)
    if not (bool(jnp.all(jnp.isfinite(base))) and float(jnp.max(jnp.abs(base))) > 0.0):
        return False
    try:
        for factor in (1e-3, 4.0):
            scaled = tuple(
                _scale_f64_arg(a, factor) if i in fidxs else a for i, a in enumerate(a64)
            )
            val = jnp.asarray(_fn(entry)(*scaled, **kw64), jnp.float64)
            if not (
                bool(jnp.all(jnp.isfinite(val)))
                and bool(jnp.allclose(val, base * factor, rtol=1e-5, atol=1e-12))
            ):
                return False
    except (TypeError, ValueError):
        return False
    return True


def test_scale_homogeneity_coverage_is_complete() -> None:
    """Every degree-1 scale-homogeneous metric is checked or explicitly excluded."""
    with jax.enable_x64(True):
        f64_homog = {e.name for e in ENTRIES if _float64_is_scale_homogeneous(e)}
    checked = set(_SCALE_HOMOGENEOUS)
    excluded = set(_NOT_SCALE_HOMOGENEOUS)
    assert checked & excluded == set(), (
        f"both checked and excluded for scale homogeneity: {sorted(checked & excluded)}"
    )
    assert checked - f64_homog == set(), (
        f"listed as scale-homogeneous but not homogeneous in float64: {sorted(checked - f64_homog)}"
    )
    assert f64_homog - (checked | excluded) == set(), (
        "scale-homogeneous in float64 but neither checked nor excluded: "
        f"{sorted(f64_homog - (checked | excluded))}"
    )
    assert excluded - f64_homog == set(), (
        f"stale _NOT_SCALE_HOMOGENEOUS entries: {sorted(excluded - f64_homog)}"
    )


@pytest.mark.parametrize("entry", SCALE_HOMOGENEOUS_ENTRIES, ids=SCALE_HOMOGENEOUS_IDS)
def test_scale_homogeneity_holds_in_float32(entry: MetricEntry) -> None:
    """Every degree-1 scale-homogeneous metric scales cleanly across 1e-30..1e30 in float32."""
    args, kwargs = _call(entry)
    fidxs = _float_arg_indices(args)
    bound = functools.partial(_fn(entry), **kwargs)
    args64_np = tuple(_to_f64_np(a) for a in args)
    with jax.enable_x64(True):
        a64 = tuple(_to_f64(a) for a in args)
        kw64 = {k: _to_f64(v) for k, v in kwargs.items()}
        ref = np.asarray(_fn(entry)(*a64, **kw64), dtype=np.float64)
        cond = _derived_condition(
            _fn(entry), a64, kw64, fidxs, is_differentiable=entry.properties.is_differentiable
        )
    jitted = jax.jit(bound) if entry.properties.is_jit_compatible else None
    for factor in _SCALE_FACTORS:
        scaled = tuple(
            _scale_f64_np_to_f32(a, factor) if i in fidxs else a for i, a in enumerate(args64_np)
        )
        expected = ref * factor
        got_eager = jnp.asarray(bound(*scaled), jnp.float32)
        assert_forward_error(
            got_eager, expected, condition=cond, what=f"{entry.name} eager scale={factor}"
        )
        if jitted is not None:
            got_jit = jnp.asarray(jitted(*scaled), jnp.float32)
            assert_forward_error(
                got_jit, expected, condition=cond, what=f"{entry.name} jit scale={factor}"
            )


@pytest.mark.parametrize("entry", TRANSLATION_ENTRIES, ids=TRANSLATION_IDS)
def test_translation_invariance_holds_in_float32(entry: MetricEntry) -> None:
    """Every metric declaring ``translation`` invariance holds across offsets 1e2..1e6."""
    args, kwargs = _call(entry)
    fidxs = _float_arg_indices(args)
    bound = functools.partial(_fn(entry), **kwargs)
    grid64_np = tuple(_snap_grid_f64_np(a) for a in args)
    with jax.enable_x64(True):
        g64 = tuple(_snap_grid_f64(a) for a in args)
        kw64 = {k: _to_f64(v) for k, v in kwargs.items()}
        ref = np.asarray(_fn(entry)(*g64, **kw64), dtype=np.float64)
        cond = _derived_condition(
            _fn(entry), g64, kw64, fidxs, is_differentiable=entry.properties.is_differentiable
        )
    jitted = jax.jit(bound) if entry.properties.is_jit_compatible else None
    for offset in _TRANSLATION_OFFSETS:
        shifted = tuple(
            _shift_f64_np_to_f32(a, offset) if i in fidxs else a for i, a in enumerate(grid64_np)
        )
        got_eager = jnp.asarray(bound(*shifted), jnp.float32)
        assert_forward_error(
            got_eager, ref, condition=cond, what=f"{entry.name} eager offset={offset}"
        )
        if jitted is not None:
            got_jit = jnp.asarray(jitted(*shifted), jnp.float32)
            assert_forward_error(
                got_jit, ref, condition=cond, what=f"{entry.name} jit offset={offset}"
            )


_PRODUCT_PRIMITIVES = frozenset({"dot_general", "conv_general_dilated"})
_HIGHEST_PRECISIONS = (
    jax.lax.Precision.HIGHEST,
    (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST),
)

JIT_ENTRIES = [entry for entry in ENTRIES if entry.properties.is_jit_compatible]
JIT_IDS = [entry.name for entry in JIT_ENTRIES]


def _iter_nested_jaxprs(value: object) -> list[jax.extend.core.Jaxpr]:
    """Extract all nested ``Jaxpr`` objects from an equation parameter value."""
    if isinstance(value, jax.extend.core.Jaxpr):
        return [value]
    inner = getattr(value, "jaxpr", None)
    if isinstance(inner, jax.extend.core.Jaxpr):
        return [inner]
    if isinstance(value, (tuple, list)):
        nested: list[jax.extend.core.Jaxpr] = []
        for item in value:
            nested.extend(_iter_nested_jaxprs(item))
        return nested
    if isinstance(value, Mapping):
        nested = []
        for item in value.values():
            nested.extend(_iter_nested_jaxprs(item))
        return nested
    return []


def _is_inexact_var(var: object) -> bool:
    """Return True when a jaxpr atom carries a floating or complex dtype."""
    aval = getattr(var, "aval", None)
    dtype = getattr(aval, "dtype", None)
    return dtype is not None and bool(jnp.issubdtype(dtype, jnp.inexact))


def _inexact_product_eqns(jaxpr: jax.extend.core.Jaxpr) -> list[jax.extend.core.JaxprEqn]:
    """Collect every inexact ``dot_general`` or ``conv_general_dilated`` equation recursively."""
    found: list[jax.extend.core.JaxprEqn] = []

    def _walk(current: jax.extend.core.Jaxpr) -> None:
        for eqn in current.eqns:
            if eqn.primitive.name in _PRODUCT_PRIMITIVES and any(
                _is_inexact_var(var) for var in (*eqn.invars, *eqn.outvars)
            ):
                found.append(eqn)
            for param in eqn.params.values():
                for child in _iter_nested_jaxprs(param):
                    _walk(child)

    _walk(jaxpr)
    return found


def _non_highest_products(
    jaxpr: jax.extend.core.Jaxpr,
) -> list[tuple[str, object]]:
    """Return ``(primitive_name, precision)`` for every inexact product without ``HIGHEST``."""
    return [
        (eqn.primitive.name, eqn.params.get("precision"))
        for eqn in _inexact_product_eqns(jaxpr)
        if eqn.params.get("precision") not in _HIGHEST_PRECISIONS
    ]


@pytest.mark.parametrize("entry", JIT_ENTRIES, ids=JIT_IDS)
def test_product_precision_is_highest(entry: MetricEntry) -> None:
    """Every inexact ``dot_general`` and ``conv_general_dilated`` uses ``Precision.HIGHEST``."""
    args, kwargs = _call(entry)
    bound = functools.partial(_fn(entry), **kwargs)

    value_jaxpr = jax.make_jaxpr(bound)(*args).jaxpr
    value_offenders = _non_highest_products(value_jaxpr)
    assert value_offenders == [], (
        f"{entry.name} (value) has inexact product(s) without Precision.HIGHEST: {value_offenders}"
    )

    if entry.properties.is_differentiable:
        first, rest = args[0], args[1:]

        def scalar_loss(x: jax.Array) -> jax.Array:
            return jnp.sum(jnp.asarray(bound(x, *rest), jnp.float32))

        for label, grad_fn in (
            ("grad", jax.grad(scalar_loss)),
            ("grad(jit)", jax.grad(jax.jit(scalar_loss))),
        ):
            grad_jaxpr = jax.make_jaxpr(grad_fn)(first).jaxpr
            grad_offenders = _non_highest_products(grad_jaxpr)
            assert grad_offenders == [], (
                f"{entry.name} ({label}) has inexact product(s) without Precision.HIGHEST: "
                f"{grad_offenders}"
            )


def test_product_precision_check_catches_default_precision() -> None:
    """Positive control: default-precision matmul/conv (including nested) is caught."""
    a = jnp.ones((4, 4), dtype=jnp.float32)
    b = jnp.ones((4, 4), dtype=jnp.float32)
    ai = jnp.ones((4, 4), dtype=jnp.int32)

    assert _non_highest_products(jax.make_jaxpr(lambda x, y: x @ y)(a, b).jaxpr) == [
        ("dot_general", None)
    ]
    assert (
        _non_highest_products(
            jax.make_jaxpr(lambda x, y: jnp.matmul(x, y, precision=jax.lax.Precision.HIGHEST))(
                a, b
            ).jaxpr
        )
        == []
    )
    assert _non_highest_products(jax.make_jaxpr(lambda x, y: x @ y)(ai, ai).jaxpr) == []

    # Default-precision convolution must be caught too.
    img = jnp.ones((1, 1, 6, 6), dtype=jnp.float32)
    kern = jnp.ones((1, 1, 3, 3), dtype=jnp.float32)
    conv_default = jax.make_jaxpr(lambda x, k: jax.lax.conv_general_dilated(x, k, (1, 1), "VALID"))(
        img, kern
    ).jaxpr
    assert _non_highest_products(conv_default) == [("conv_general_dilated", None)]
    conv_highest = jax.make_jaxpr(
        lambda x, k: jax.lax.conv_general_dilated(
            x, k, (1, 1), "VALID", precision=jax.lax.Precision.HIGHEST
        )
    )(img, kern).jaxpr
    assert _non_highest_products(conv_highest) == []

    # Nested branch inside lax.cond must be walked too.
    cond_jaxpr = jax.make_jaxpr(
        lambda pred, x, y: jax.lax.cond(
            pred,
            lambda pair: jnp.matmul(pair[0], pair[1], precision=jax.lax.Precision.HIGHEST),
            lambda pair: pair[0] @ pair[1],
            (x, y),
        )
    )(jnp.array(True), a, b).jaxpr
    assert _non_highest_products(cond_jaxpr) == [("dot_general", None)]


def test_product_precision_check_catches_custom_vjp_backward_without_precision() -> None:
    """Positive control: a ``custom_vjp`` backward rule without explicit precision is caught."""

    @jax.custom_vjp
    def _prod(x: jax.Array) -> jax.Array:
        return jnp.sum(jnp.matmul(x, x.T, precision=jax.lax.Precision.HIGHEST))

    def _prod_fwd(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _prod(x), x

    def _prod_bwd(res: jax.Array, g: jax.Array) -> tuple[jax.Array]:
        return (g * (res @ res.T),)

    _prod.defvjp(_prod_fwd, _prod_bwd)

    x = jnp.ones((4, 4), dtype=jnp.float32)
    assert _non_highest_products(jax.make_jaxpr(_prod)(x).jaxpr) == []
    assert _non_highest_products(jax.make_jaxpr(jax.grad(_prod))(x).jaxpr) == [
        ("dot_general", None)
    ]


def test_non_default_and_plugin_product_precision_is_highest() -> None:
    """Paths the default-argument registry walk cannot trace still state ``Precision.HIGHEST``."""
    rng = np.random.default_rng(169)
    vec_a = _f32(rng.normal(size=4))
    vec_b = _f32(rng.normal(size=4))
    spd_a = _f32((raw := rng.normal(size=(4, 4))) @ raw.T + 4.0 * np.eye(4))
    spd_b = _f32((raw2 := rng.normal(size=(4, 4))) @ raw2.T + 4.0 * np.eye(4))
    sub_u = _f32(np.linalg.qr(rng.normal(size=(6, 3)))[0])
    sub_v = _f32(np.linalg.qr(rng.normal(size=(6, 3)))[0])

    def _assert_clean(label: str, fn: Callable[..., object], *args: jax.Array) -> None:
        val_offenders = _non_highest_products(jax.make_jaxpr(fn)(*args).jaxpr)
        assert val_offenders == [], f"{label} (value): {val_offenders}"

    def _assert_clean_with_grad(label: str, fn: Callable[..., jax.Array], *args: jax.Array) -> None:
        _assert_clean(label, fn, *args)
        grad_fn = jax.grad(lambda *xs: jnp.sum(jnp.asarray(fn(*xs), jnp.float32)), argnums=0)
        grad_offenders = _non_highest_products(jax.make_jaxpr(grad_fn)(*args).jaxpr)
        assert grad_offenders == [], f"{label} (grad): {grad_offenders}"

    _assert_clean_with_grad(
        "mahalanobis_distance(precision_matrix=...)",
        lambda a, b, p: mahalanobis_distance(a, b, precision_matrix=p),
        vec_a,
        vec_b,
        spd_a,
    )
    _assert_clean_with_grad(
        "frechet_distance",
        frechet_distance,
        vec_a,
        spd_a,
        vec_b,
        spd_b,
    )
    _assert_clean(
        "grassmann_distance(rank_deficient='ye_lim')",
        lambda u, v: grassmann_distance(u, v, rank_deficient="ye_lim"),
        sub_u,
        sub_v,
    )

    # Balanced Sinkhorn implicit JVP / Schur CG backward path.
    cost_sq = _f32(rng.uniform(0.1, 1.0, (4, 5)))
    mu4 = jax.nn.softmax(_f32(rng.normal(size=4)))
    nu5 = jax.nn.softmax(_f32(rng.normal(size=5)))
    _assert_clean_with_grad(
        "sinkhorn_plan",
        lambda c, m, n: sinkhorn_plan(c, m, n, regularization=0.5).plan,
        cost_sq,
        mu4,
        nu5,
    )

    # Unbalanced Sinkhorn implicit JVP / both n_rows <= n_cols and n_rows > n_cols Schur branches.
    _assert_clean_with_grad(
        "unbalanced_sinkhorn_plan(rows<=cols)",
        lambda c, m, n: unbalanced_sinkhorn_plan(c, mu=m, nu=n, epsilon=0.5, rho=1.0),
        cost_sq,
        mu4,
        nu5,
    )
    _assert_clean_with_grad(
        "unbalanced_sinkhorn_plan(rows>cols)",
        lambda c, m, n: unbalanced_sinkhorn_plan(c, mu=m, nu=n, epsilon=0.5, rho=1.0),
        cost_sq.T,
        nu5,
        mu4,
    )

    # LPIPS plugin channel-weighted projection (value + grad).
    lpips = LPIPSMetric(backbone=None, feature_channels=(4,), pretrained=False, rngs=nnx.Rngs(0))
    lpips.train()
    feat_a = _f32(rng.normal(size=(2, 4, 4, 4)))
    feat_b = _f32(rng.normal(size=(2, 4, 4, 4)))
    _assert_clean_with_grad(
        "LPIPSMetric.compute_per_sample",
        lambda a, b: lpips.compute_per_sample([a], [b]),
        feat_a,
        feat_b,
    )


_CUDA_EXPORT_HOST_CALLBACK_METRICS: frozenset[str] = frozenset({"earth_movers_distance"})


def _jaxpr_has_primitive(jaxpr: jax.extend.core.Jaxpr, primitive_name: str) -> bool:
    """Return True if ``primitive_name`` appears anywhere in ``jaxpr`` or its nested jaxprs."""
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == primitive_name:
            return True
        for param in eqn.params.values():
            for child in _iter_nested_jaxprs(param):
                if _jaxpr_has_primitive(child, primitive_name):
                    return True
    return False


def _mlir_ir_without_locs(mlir: str) -> str:
    """Drop MLIR ``#loc`` debug definitions so Python function names cannot spoof IR checks."""
    return "\n".join(line for line in mlir.splitlines() if not line.lstrip().startswith("#loc"))


@pytest.mark.parametrize("entry", JIT_ENTRIES, ids=JIT_IDS)
def test_cuda_export_omits_gesvdj(entry: MetricEntry) -> None:
    """CUDA StableHLO exports of registered metrics never lower to cuSOLVER ``gesvdj``."""
    args, kwargs = _call(entry)
    bound = functools.partial(_fn(entry), **kwargs)

    if entry.name in _CUDA_EXPORT_HOST_CALLBACK_METRICS and jax.default_backend() != "gpu":
        # Host-callback metrics cannot cross-platform export from CPU to CUDA; verify the
        # exemption is still live and no ``svd`` primitive appears in value or grad jaxprs.
        value_jaxpr = jax.make_jaxpr(bound)(*args).jaxpr
        assert _jaxpr_has_primitive(value_jaxpr, "pure_callback"), (
            f"{entry.name} no longer uses pure_callback; remove from host-callback exemption"
        )
        assert not _jaxpr_has_primitive(value_jaxpr, "svd"), f"{entry.name} (value) uses svd"
        if entry.properties.is_differentiable:
            first, rest = args[0], args[1:]
            grad_fn = jax.grad(lambda x: jnp.sum(jnp.asarray(bound(x, *rest), jnp.float32)))
            grad_jaxpr = jax.make_jaxpr(grad_fn)(first).jaxpr
            assert not _jaxpr_has_primitive(grad_jaxpr, "svd"), f"{entry.name} (grad) uses svd"
        return

    specs = tuple(
        jax.ShapeDtypeStruct(jnp.asarray(arg).shape, jnp.asarray(arg).dtype) for arg in args
    )
    value_mlir = _mlir_ir_without_locs(
        jax.export.export(jax.jit(bound), platforms=("cuda",))(*specs).mlir_module()
    )
    assert "gesvdj" not in value_mlir, f"{entry.name} (value) lowers to cuSOLVER gesvdj on CUDA"

    if entry.properties.is_differentiable:
        first, rest = args[0], args[1:]
        first_spec = jax.ShapeDtypeStruct(jnp.asarray(first).shape, jnp.asarray(first).dtype)

        def scalar_loss(x: jax.Array) -> jax.Array:
            return jnp.sum(jnp.asarray(bound(x, *rest), jnp.float32))

        grad_mlir = _mlir_ir_without_locs(
            jax.export.export(jax.jit(jax.grad(scalar_loss)), platforms=("cuda",))(
                first_spec
            ).mlir_module()
        )
        assert "gesvdj" not in grad_mlir, f"{entry.name} (grad) lowers to cuSOLVER gesvdj on CUDA"


def test_cuda_export_gesvdj_check_catches_default_svd() -> None:
    """Positive control: default ``jnp.linalg.svd`` emits ``gesvdj`` on CUDA; shared helper omits it."""
    spec = jax.ShapeDtypeStruct((6, 4), jnp.float32)
    default_mlir = _mlir_ir_without_locs(
        jax.export.export(
            jax.jit(lambda x: jnp.linalg.svd(x, compute_uv=False)), platforms=("cuda",)
        )(spec).mlir_module()
    )
    assert "gesvdj" in default_mlir

    safe_mlir = _mlir_ir_without_locs(
        jax.export.export(jax.jit(singular_values), platforms=("cuda",))(spec).mlir_module()
    )
    assert "gesvdj" not in safe_mlir


def _to_f32(value: object) -> object:
    return jnp.asarray(value, jnp.float32) if _is_float_array(value) else value


def _has_float_inputs(entry: MetricEntry) -> bool:
    args, kwargs = _call(entry)
    return any(_is_float_array(a) for a in args) or any(_is_float_array(v) for v in kwargs.values())


JIT_FLOAT_ENTRIES = [entry for entry in JIT_ENTRIES if _has_float_inputs(entry)]
JIT_FLOAT_IDS = [entry.name for entry in JIT_FLOAT_ENTRIES]

# Pre-existing metrics outside #177 that return float64 on float32 inputs under x64
# (integer confusion counts summed in int64, default float_ one-hot, or rankdata).
_FLOAT32_X64_UPCAST_EXCLUSIONS: frozenset[str] = frozenset(
    {
        "dice_coefficient",
        "event_reliability",
        "f1_score",
        "iou",
        "precision",
        "recall",
        "sensitivity",
        "spearman_rank_correlation",
        "specificity",
    }
)


def _float64_narrowing_casts(jaxpr: jax.extend.core.Jaxpr) -> list[tuple[str, str]]:
    """Collect every ``convert_element_type`` equation narrowing ``float64`` to ``float32``."""
    found: list[tuple[str, str]] = []

    def _walk(current: jax.extend.core.Jaxpr) -> None:
        for eqn in current.eqns:
            if eqn.primitive.name == "convert_element_type":
                in_dtype = getattr(getattr(eqn.invars[0], "aval", None), "dtype", None)
                out_dtype = eqn.params.get("new_dtype")
                if in_dtype == jnp.float64 and out_dtype == jnp.float32:
                    found.append((str(in_dtype), str(out_dtype)))
            for param in eqn.params.values():
                for child in _iter_nested_jaxprs(param):
                    _walk(child)

    _walk(jaxpr)
    return found


@pytest.mark.parametrize("entry", JIT_FLOAT_ENTRIES, ids=JIT_FLOAT_IDS)
def test_float64_inputs_do_not_narrow_to_float32(entry: MetricEntry) -> None:
    """Under ``jax.enable_x64(True)``, no floating-input metric casts ``float64`` to ``float32``."""
    args, kwargs = _call(entry)
    with jax.enable_x64(True):
        args64 = tuple(_to_f64(a) for a in args)
        kwargs64 = {k: _to_f64(v) for k, v in kwargs.items()}
        bound64 = functools.partial(_fn(entry), **kwargs64)
        value_jaxpr = jax.make_jaxpr(bound64)(*args64).jaxpr
        offenders = _float64_narrowing_casts(value_jaxpr)
    assert offenders == [], (
        f"{entry.name} narrows float64 to float32 in value jaxpr: {len(offenders)} cast(s)"
    )


def test_float64_narrowing_check_catches_float32_cast() -> None:
    """Positive control: direct and nested ``float64`` -> ``float32`` casts are caught."""
    with jax.enable_x64(True):
        x64 = jnp.ones((4,), dtype=jnp.float64)
        direct = jax.make_jaxpr(lambda x: jnp.asarray(x, dtype=jnp.float32))(x64).jaxpr
        assert _float64_narrowing_casts(direct) == [("float64", "float32")]

        nested = jax.make_jaxpr(
            lambda pred, x: jax.lax.cond(
                pred,
                lambda a: a,
                lambda a: jnp.asarray(a, dtype=jnp.float32).astype(jnp.float64),
                x,
            )
        )(jnp.array(True), x64).jaxpr
        assert _float64_narrowing_casts(nested) == [("float64", "float32")]

        clean = jax.make_jaxpr(lambda x: x * jnp.asarray(2.0, dtype=x.dtype))(x64).jaxpr
        assert _float64_narrowing_casts(clean) == []


def test_frechet_distance_and_non_default_branches_preserve_float64() -> None:
    """Unregistered ``frechet_distance`` and non-default branches preserve ``float64`` under x64."""
    rng = np.random.default_rng(177)
    with jax.enable_x64(True):
        mu_a = jnp.asarray(rng.normal(size=4), dtype=jnp.float64)
        mu_b = jnp.asarray(rng.normal(size=4), dtype=jnp.float64)
        raw_a = rng.normal(size=(4, 4))
        raw_b = rng.normal(size=(4, 4))
        cov_a = jnp.asarray(raw_a @ raw_a.T + 4.0 * np.eye(4), dtype=jnp.float64)
        cov_b = jnp.asarray(raw_b @ raw_b.T + 4.0 * np.eye(4), dtype=jnp.float64)

        fd_jaxpr = jax.make_jaxpr(frechet_distance)(mu_a, cov_a, mu_b, cov_b).jaxpr
        assert _float64_narrowing_casts(fd_jaxpr) == []
        assert frechet_distance(mu_a, cov_a, mu_b, cov_b).dtype == jnp.float64
        assert (
            frechet_distance(
                mu_a.astype(jnp.float32),
                cov_a.astype(jnp.float32),
                mu_b.astype(jnp.float32),
                cov_b.astype(jnp.float32),
            ).dtype
            == jnp.float32
        )

        # Non-default branches of affected metrics:
        sub_u = jnp.asarray(np.linalg.qr(rng.normal(size=(6, 3)))[0], dtype=jnp.float64)
        sub_v = jnp.asarray(np.linalg.qr(rng.normal(size=(6, 2)))[0], dtype=jnp.float64)
        ye_lim_fn = functools.partial(grassmann_distance, rank_deficient="ye_lim")
        assert _float64_narrowing_casts(jax.make_jaxpr(ye_lim_fn)(sub_u, sub_v).jaxpr) == []
        assert ye_lim_fn(sub_u, sub_v).dtype == jnp.float64
        assert ye_lim_fn(sub_u.astype(jnp.float32), sub_v.astype(jnp.float32)).dtype == jnp.float32

        adj64 = jnp.asarray(np.triu(rng.uniform(0.2, 1.0, (6, 6)), 1), dtype=jnp.float64)
        adj64 = adj64 + adj64.T
        w_sp = functools.partial(shortest_path_distance, weighted=True)
        assert _float64_narrowing_casts(jax.make_jaxpr(w_sp)(adj64).jaxpr) == []
        assert w_sp(adj64).dtype == jnp.float64
        assert w_sp(adj64.astype(jnp.float32)).dtype == jnp.float32

        lp64 = jnp.asarray(-rng.uniform(0.1, 3.0, 16), dtype=jnp.float64)
        mask_bool = jnp.asarray(rng.random(16) > 0.3)
        mask64 = mask_bool.astype(jnp.float64)
        for m in (mask_bool, mask64):
            assert _float64_narrowing_casts(jax.make_jaxpr(perplexity)(lp64, mask=m).jaxpr) == []
            assert perplexity(lp64, mask=m).dtype == jnp.float64
        assert perplexity(lp64.astype(jnp.float32), mask=mask_bool).dtype == jnp.float32

        probs64 = jax.nn.softmax(jnp.asarray(rng.normal(size=(20, 4)), dtype=jnp.float64), axis=-1)
        is_fn = functools.partial(inception_score_per_split, splits=4)
        assert _float64_narrowing_casts(jax.make_jaxpr(is_fn)(probs64).jaxpr) == []
        assert is_fn(probs64).dtype == jnp.float64
        assert is_fn(probs64.astype(jnp.float32)).dtype == jnp.float32

        img64_a = jnp.asarray(rng.uniform(0.0, 1.0, (48, 48, 3)), dtype=jnp.float64)
        img64_b = jnp.asarray(rng.uniform(0.0, 1.0, (48, 48, 3)), dtype=jnp.float64)
        ms_fn = functools.partial(ms_ssim, power_factors=(0.5, 0.5))
        assert _float64_narrowing_casts(jax.make_jaxpr(ms_fn)(img64_a, img64_b).jaxpr) == []
        assert ms_fn(img64_a, img64_b).dtype == jnp.float64
        assert ms_fn(img64_a.astype(jnp.float32), img64_b.astype(jnp.float32)).dtype == jnp.float32


FLOAT32_X64_ENTRIES = [
    entry for entry in JIT_FLOAT_ENTRIES if entry.name not in _FLOAT32_X64_UPCAST_EXCLUSIONS
]
FLOAT32_X64_IDS = [entry.name for entry in FLOAT32_X64_ENTRIES]


@pytest.mark.parametrize("entry", FLOAT32_X64_ENTRIES, ids=FLOAT32_X64_IDS)
def test_float32_input_stays_float32_under_x64(entry: MetricEntry) -> None:
    """Under ``jax.enable_x64(True)``, ``float32`` inputs still return ``float32``."""
    args, kwargs = _call(entry)
    with jax.enable_x64(True):
        args32 = tuple(_to_f32(a) for a in args)
        kwargs32 = {k: _to_f32(v) for k, v in kwargs.items()}
        out = jnp.asarray(_fn(entry)(*args32, **kwargs32))
    assert out.dtype == jnp.float32, f"{entry.name}: float32 input returned {out.dtype} under x64"


_FLOAT64_FIXED_NAMES: tuple[str, ...] = (
    "demographic_parity_ratio",
    "disparate_impact_ratio",
    "equal_opportunity_difference",
    "equalized_odds_difference",
    "graph_edit_distance_approx",
    "grassmann_distance",
    "inception_score",
    "jaccard_distance",
    "matthews_corrcoef",
    "mel_cepstral_distortion",
    "ms_ssim",
    "perplexity",
    "psnr",
    "recall_at_k",
    "shortest_path_distance",
    "ultrahyperbolic_distance",
)

_FLOAT64_FIXED_ENTRIES = [entry for entry in ENTRIES if entry.name in _FLOAT64_FIXED_NAMES]
_FLOAT64_FIXED_IDS = [entry.name for entry in _FLOAT64_FIXED_ENTRIES]


def _cast_float_value(value: object, dtype: jnp.dtype) -> object:
    return jnp.asarray(value, dtype=dtype) if _is_float_array(value) else value


@pytest.mark.parametrize("entry", _FLOAT64_FIXED_ENTRIES, ids=_FLOAT64_FIXED_IDS)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_fixed_metrics_compose_under_transforms_in_float32_and_float64(
    entry: MetricEntry, dtype: jnp.dtype
) -> None:
    """Fixed metrics preserve dtype across jit, vmap, scan, checkpoint, grad, and grad(jit)."""
    args, kwargs = _call(entry)
    with jax.enable_x64(True):
        typed_args = tuple(_cast_float_value(a, dtype) for a in args)
        typed_kwargs = {k: _cast_float_value(v, dtype) for k, v in kwargs.items()}
        bound = functools.partial(_fn(entry), **typed_kwargs)

        eager = jnp.asarray(bound(*typed_args))
        assert eager.dtype == dtype
        assert bool(jnp.all(jnp.isfinite(eager)))

        jitted = jnp.asarray(jax.jit(bound)(*typed_args))
        assert jitted.dtype == dtype
        assert _close(jitted, eager)

        batched_args = tuple(
            jnp.stack([a, a], axis=0) if isinstance(a, jax.Array) else a for a in typed_args
        )
        in_axes = tuple(0 if isinstance(a, jax.Array) else None for a in typed_args)
        vmapped = jnp.asarray(jax.jit(jax.vmap(bound, in_axes=in_axes))(*batched_args))
        assert vmapped.dtype == dtype
        assert _close(vmapped[0], eager)

        def _scan_body(carry: jax.Array, xs: tuple[object, ...]) -> tuple[jax.Array, jax.Array]:
            val = jnp.asarray(bound(*xs))
            return carry + jnp.sum(val), val

        _, scanned = jax.jit(lambda xs: jax.lax.scan(_scan_body, jnp.zeros((), dtype=dtype), xs))(
            batched_args
        )
        assert scanned.dtype == dtype
        assert _close(scanned[0], eager)

        remat_val = jnp.asarray(jax.jit(jax.checkpoint(bound))(*typed_args))
        assert remat_val.dtype == dtype
        assert _close(remat_val, eager)

        if entry.properties.is_differentiable:
            first, rest = typed_args[0], typed_args[1:]

            def _loss(x: jax.Array) -> jax.Array:
                return jnp.sum(jnp.asarray(bound(x, *rest)))

            for grad_fn in (
                jax.grad(_loss),
                jax.grad(jax.jit(_loss)),
                jax.grad(jax.checkpoint(_loss)),
            ):
                grad_val = grad_fn(first)
                assert grad_val.dtype == dtype
                assert bool(jnp.all(jnp.isfinite(grad_val)))
                assert bool(jnp.any(grad_val != 0))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_frechet_distance_composes_under_transforms_in_float32_and_float64(
    dtype: jnp.dtype,
) -> None:
    """``frechet_distance`` preserves dtype across jit, vmap, scan, checkpoint, grad, grad(jit)."""
    rng = np.random.default_rng(177)
    raw_a = rng.normal(size=(4, 4))
    raw_b = rng.normal(size=(4, 4))
    with jax.enable_x64(True):
        args = (
            jnp.asarray(rng.normal(size=4), dtype=dtype),
            jnp.asarray(raw_a @ raw_a.T + 4.0 * np.eye(4), dtype=dtype),
            jnp.asarray(rng.normal(size=4), dtype=dtype),
            jnp.asarray(raw_b @ raw_b.T + 4.0 * np.eye(4), dtype=dtype),
        )
        eager = frechet_distance(*args)
        assert eager.dtype == dtype
        assert bool(jnp.isfinite(eager))

        jitted = jax.jit(frechet_distance)(*args)
        assert jitted.dtype == dtype
        assert _close(jitted, eager)

        batched = tuple(jnp.stack([a, a], axis=0) for a in args)
        vmapped = jax.jit(jax.vmap(frechet_distance))(*batched)
        assert vmapped.dtype == dtype
        assert _close(vmapped[0], eager)

        _, scanned = jax.jit(
            lambda xs: jax.lax.scan(
                lambda carry, x: (carry + frechet_distance(*x), frechet_distance(*x)),
                jnp.zeros((), dtype=dtype),
                xs,
            )
        )(batched)
        assert scanned.dtype == dtype
        assert _close(scanned[0], eager)

        remat_val = jax.jit(jax.checkpoint(frechet_distance))(*args)
        assert remat_val.dtype == dtype
        assert _close(remat_val, eager)

        def _loss(mu_a: jax.Array) -> jax.Array:
            return frechet_distance(mu_a, args[1], args[2], args[3])

        for grad_fn in (jax.grad(_loss), jax.grad(jax.jit(_loss)), jax.grad(jax.checkpoint(_loss))):
            grad_val = grad_fn(args[0])
            assert grad_val.dtype == dtype
            assert bool(jnp.all(jnp.isfinite(grad_val)))
            assert bool(jnp.any(grad_val != 0))


@pytest.mark.parametrize("narrow_dtype", [jnp.float16, jnp.bfloat16], ids=["float16", "bfloat16"])
def test_fixed_metrics_promote_narrow_floats_to_float32_under_x64(
    narrow_dtype: jnp.dtype,
) -> None:
    """Narrow floating inputs (float16, bfloat16) compute in float32 even under x64."""
    with jax.enable_x64(True):
        for entry in _FLOAT64_FIXED_ENTRIES:
            args, kwargs = _call(entry)
            narrow_args = tuple(_cast_float_value(a, narrow_dtype) for a in args)
            narrow_kwargs = {k: _cast_float_value(v, narrow_dtype) for k, v in kwargs.items()}
            out = jnp.asarray(_fn(entry)(*narrow_args, **narrow_kwargs))
            assert out.dtype == jnp.float32, (
                f"{entry.name}: {narrow_dtype} input returned {out.dtype} under x64"
            )


def test_float32_x64_exclusions_still_upcast() -> None:
    """Every entry in ``_FLOAT32_X64_UPCAST_EXCLUSIONS`` still upcasts ``float32`` under x64."""
    by_name = {entry.name: entry for entry in JIT_FLOAT_ENTRIES}
    unknown = sorted(_FLOAT32_X64_UPCAST_EXCLUSIONS - set(by_name))
    assert unknown == [], f"unknown _FLOAT32_X64_UPCAST_EXCLUSIONS: {unknown}"

    stale: list[str] = []
    with jax.enable_x64(True):
        for name in sorted(_FLOAT32_X64_UPCAST_EXCLUSIONS):
            entry = by_name[name]
            args, kwargs = _call(entry)
            args32 = tuple(_to_f32(a) for a in args)
            kwargs32 = {k: _to_f32(v) for k, v in kwargs.items()}
            out = jnp.asarray(_fn(entry)(*args32, **kwargs32))
            if out.dtype == jnp.float32:
                stale.append(name)

    assert stale == [], f"stale _FLOAT32_X64_UPCAST_EXCLUSIONS (now float32): {stale}"
