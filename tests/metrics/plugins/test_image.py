"""Tests for image backbone plugins (FID, Inception Score, LPIPS).

All tests use pre-extracted features / mock probabilities to avoid
requiring InceptionV3 weights in CI.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from calibrax.core.protocols import StatefulMetricProtocol
from calibrax.metrics.functional.generative import inception_score
from calibrax.metrics.plugins.image import FIDMetric, InceptionScoreMetric, LPIPSMetric


def _class_probabilities(kind: str) -> np.ndarray:
    """Seeded class probabilities: dense, with exact zeros, or one-hot."""
    rng = np.random.default_rng(3)
    if kind == "one_hot":
        return np.eye(10, dtype=np.float32)[rng.integers(0, 10, 64)]
    probabilities = rng.dirichlet(np.full(10, 0.05), 64).astype(np.float32)
    if kind == "with_zeros":
        probabilities[probabilities < 1e-3] = 0.0
    return probabilities / probabilities.sum(axis=1, keepdims=True)


class TestFIDMetric:
    """Tests for FIDMetric."""

    def test_identical_distributions(self) -> None:
        fid = FIDMetric()
        features = jnp.ones((50, 64))
        fid.update(real=features, generated=features)
        result = fid.compute()
        assert result["fid"] == pytest.approx(0.0, abs=1e-3)

    def test_different_distributions(self) -> None:
        fid = FIDMetric()
        real = jnp.zeros((50, 64))
        generated = jnp.ones((50, 64))
        fid.update(real=real, generated=generated)
        result = fid.compute()
        assert result["fid"] > 0.0

    def test_reset_clears_state(self) -> None:
        fid = FIDMetric()
        features = jnp.ones((10, 32))
        fid.update(real=features, generated=features)
        fid.reset()
        result = fid.compute()
        assert result["fid"] == float("inf")

    def test_multiple_batches(self) -> None:
        fid = FIDMetric()
        batch1 = jnp.ones((10, 32))
        batch2 = jnp.ones((15, 32)) * 1.01
        fid.update(real=batch1, generated=batch1)
        fid.update(real=batch2, generated=batch2)
        result = fid.compute()
        assert result["fid"] == pytest.approx(0.0, abs=0.1)

    def test_compute_without_update(self) -> None:
        fid = FIDMetric()
        result = fid.compute()
        assert result["fid"] == float("inf")

    def test_conforms_to_protocol(self) -> None:
        fid = FIDMetric()
        assert isinstance(fid, StatefulMetricProtocol)

    def test_raw_images_without_extractor_raises_runtime_error(self) -> None:
        fid = FIDMetric()
        imgs = jnp.zeros((2, 32, 32, 3), dtype=jnp.float32)
        with pytest.raises(RuntimeError, match="load_backbone=True") as exc_info:
            fid.update(real=imgs, generated=imgs)
        assert "feature_extractor=" in str(exc_info.value)

    def test_conflicting_constructor_arguments_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="weights_path"):
            FIDMetric(weights_path="fake_inception.pth")
        with pytest.raises(ValueError, match="load_backbone"):
            FIDMetric(feature_extractor=lambda x: x, load_backbone=True)


class TestInceptionScoreMetric:
    """Tests for InceptionScoreMetric."""

    def test_confident_diverse(self) -> None:
        """High IS when predictions are confident and diverse."""
        is_metric = InceptionScoreMetric()
        # Each sample is confident (one-hot) but different classes
        probs = jnp.eye(10)  # 10 samples, each confident in a different class
        is_metric.update(probabilities=probs)
        result = is_metric.compute()
        assert result["inception_score"] > 5.0

    def test_uniform_predictions(self) -> None:
        """Low IS when all predictions are uniform."""
        is_metric = InceptionScoreMetric()
        probs = jnp.ones((20, 10)) / 10
        is_metric.update(probabilities=probs)
        result = is_metric.compute()
        assert result["inception_score"] == pytest.approx(1.0, abs=0.1)

    @pytest.mark.parametrize("kind", ["dense", "with_zeros", "one_hot"])
    def test_matches_functional_single_split(self, kind: str) -> None:
        """Accumulated batches score as one split of the functional inception score.

        Measured agreement is within 2.2e-6 relative, exact zeros included.
        """
        probabilities = _class_probabilities(kind)
        is_metric = InceptionScoreMetric()
        is_metric.update(probabilities=jnp.asarray(probabilities[:40]))
        is_metric.update(probabilities=jnp.asarray(probabilities[40:]))
        expected = float(inception_score(jnp.asarray(probabilities), splits=1))
        assert is_metric.compute()["inception_score"] == pytest.approx(expected, rel=1e-5)

    def test_reset(self) -> None:
        is_metric = InceptionScoreMetric()
        probs = jnp.eye(5)
        is_metric.update(probabilities=probs)
        is_metric.reset()
        result = is_metric.compute()
        assert result["inception_score"] == 0.0

    def test_compute_without_update(self) -> None:
        is_metric = InceptionScoreMetric()
        result = is_metric.compute()
        assert result["inception_score"] == 0.0

    def test_conforms_to_protocol(self) -> None:
        is_metric = InceptionScoreMetric()
        assert isinstance(is_metric, StatefulMetricProtocol)

    def test_raw_images_without_extractor_raises_runtime_error(self) -> None:
        is_metric = InceptionScoreMetric()
        imgs = jnp.zeros((2, 32, 32, 3), dtype=jnp.float32)
        with pytest.raises(RuntimeError, match="load_backbone=True") as exc_info:
            is_metric.update(images=imgs)
        assert "feature_extractor=" in str(exc_info.value)

    def test_conflicting_constructor_arguments_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="weights_path"):
            InceptionScoreMetric(weights_path="fake_inception.pth")
        with pytest.raises(ValueError, match="load_backbone"):
            InceptionScoreMetric(feature_extractor=lambda x: x, load_backbone=True)


class TestLPIPSMetric:
    """Tests for LPIPSMetric."""

    def test_creation_with_rngs(self) -> None:
        lpips = LPIPSMetric(rngs=nnx.Rngs(0))
        assert lpips.name == "lpips"

    def test_is_nnx_module(self) -> None:
        lpips = LPIPSMetric(rngs=nnx.Rngs(0))
        assert isinstance(lpips, nnx.Module)

    def test_has_learned_weights(self) -> None:
        lpips = LPIPSMetric(rngs=nnx.Rngs(0))
        assert len(lpips._layer_weights) == 5  # Default 5 VGG layers

    def test_conflicting_constructor_arguments_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="weights_path"):
            LPIPSMetric(backbone="squeeze", weights_path="fake_squeeze.safetensors")

        class _DummyExtractor(nnx.Module):
            pass

        with pytest.raises(ValueError, match="load_backbone"):
            LPIPSMetric(backbone="squeeze", feature_extractor=_DummyExtractor(), load_backbone=True)

    def test_inherits_nnx_mode_switching(self) -> None:
        """nnx.Module provides train() for mode switching."""
        lpips = LPIPSMetric(rngs=nnx.Rngs(0))
        lpips.train()  # inherited from nnx.Module
