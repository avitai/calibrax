"""Tests for image quality metrics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.core.models import MetricDirection
from calibrax.metrics import MetricRegistry
from calibrax.metrics.functional.image import (
    ms_ssim,
    psnr,
    ssim,
    vendi_score,
)


def _windowed_ssim(a: jax.Array, b: jax.Array, max_val: jax.Array) -> jax.Array:
    """Wang et al. (2004) eq. 13 with central moments of each 11 x 11 Gaussian window.

    The variances and the covariance are sums of products of deviations from the window's own
    mean, so no two large numbers are subtracted. Edges are replicated, as ``ssim`` pads them.
    """
    size, sigma = 11, 1.5
    offsets = jnp.arange(size) - size // 2
    weights = jnp.exp(-(offsets**2) / (2.0 * sigma**2))
    window = jnp.outer(weights, weights) / jnp.sum(weights) ** 2
    rows = jnp.arange(a.shape[0])[:, None] + offsets
    columns = jnp.arange(a.shape[1])[:, None] + offsets
    index = (
        jnp.clip(rows, 0, a.shape[0] - 1)[:, None, :, None],
        jnp.clip(columns, 0, a.shape[1] - 1)[None, :, None, :],
    )

    def expectation(patches: jax.Array) -> jax.Array:
        return jnp.sum(window * patches, axis=(-2, -1), keepdims=True)

    patches_a, patches_b = a[index], b[index]
    mean_a, mean_b = expectation(patches_a), expectation(patches_b)
    deviation_a, deviation_b = patches_a - mean_a, patches_b - mean_b
    c1, c2 = (0.01 * max_val) ** 2, (0.03 * max_val) ** 2
    luminance = (2.0 * mean_a * mean_b + c1) / (mean_a**2 + mean_b**2 + c1)
    contrast_structure = (2.0 * expectation(deviation_a * deviation_b) + c2) / (
        expectation(deviation_a**2) + expectation(deviation_b**2) + c2
    )
    return jnp.mean(luminance * contrast_structure)


class TestPSNR:
    """Tests for psnr."""

    def test_identical_images(self) -> None:
        img = jnp.ones((16, 16)) * 0.5
        result = psnr(img, img)
        assert result > 60  # Very high for identical images

    def test_known_value(self) -> None:
        # MSE = 0.01, max_val = 1.0 → PSNR = 10*log10(1/0.01) = 20 dB
        a = jnp.zeros((100,))
        b = jnp.ones((100,)) * 0.1  # MSE = 0.01
        result = psnr(a, b, max_val=1.0)
        assert result == pytest.approx(20.0, abs=0.1)

    def test_different_max_val(self) -> None:
        a = jnp.zeros((100,))
        b = jnp.ones((100,)) * 25.5  # MSE ~= 650.25 for uint8 range
        result = psnr(a, b, max_val=255.0)
        assert isinstance(result, jax.Array)

    def test_returns_jax_scalar(self) -> None:
        img = jnp.ones((8, 8))
        result = psnr(img, img)
        assert isinstance(result, jax.Array)


class TestSSIM:
    """Tests for ssim."""

    def test_identical_images(self) -> None:
        img = jnp.ones((32, 32)) * 0.5
        result = ssim(img, img)
        assert result == pytest.approx(1.0, abs=1e-3)

    def test_completely_different(self) -> None:
        a = jnp.zeros((32, 32))
        b = jnp.ones((32, 32))
        result = ssim(a, b)
        assert result < 0.1

    def test_range(self) -> None:
        a = jnp.ones((32, 32)) * 0.3
        b = jnp.ones((32, 32)) * 0.7
        result = ssim(a, b)
        assert -0.01 <= result <= 1.01

    def test_multichannel(self) -> None:
        img = jnp.ones((32, 32, 3)) * 0.5
        result = ssim(img, img)
        assert result == pytest.approx(1.0, abs=1e-3)

    def test_symmetry(self) -> None:
        a = jnp.ones((32, 32)) * 0.3
        b = jnp.ones((32, 32)) * 0.7
        assert ssim(a, b) == pytest.approx(ssim(b, a), abs=1e-6)

    def test_dynamic_range_may_be_a_float_or_traced(self) -> None:
        """A range read from the data is traced under ``jit``; both forms match the reference."""
        rng = np.random.default_rng(0)
        target = 1000.0 * rng.random((32, 32), dtype=np.float32)
        prediction = 0.8 * target + 200.0 * rng.random((32, 32), dtype=np.float32)
        data_range = np.ptp(target)
        inputs = [np.asarray(x, dtype=np.float64) for x in (prediction, target, data_range)]
        condition = mixed_condition_number(_windowed_ssim, *inputs)
        with jax.enable_x64(True):
            reference = np.asarray(_windowed_ssim(*(jnp.asarray(x) for x in inputs)))
        traced = jax.jit(lambda p, t, r: ssim(p, t, max_val=r))(prediction, target, data_range)
        concrete = ssim(prediction, target, max_val=float(data_range))
        assert_forward_error(traced, reference, condition=condition, what="traced range")
        assert_forward_error(concrete, reference, condition=condition, what="float range")

    def test_returns_jax_scalar(self) -> None:
        img = jnp.ones((32, 32))
        result = ssim(img, img)
        assert isinstance(result, jax.Array)


class TestMSSSIM:
    """Tests for ms_ssim."""

    def test_identical_images(self) -> None:
        img = jnp.ones((160, 160)) * 0.5
        result = ms_ssim(img, img)
        assert result == pytest.approx(1.0, abs=1e-3)

    def test_range(self) -> None:
        a = jnp.ones((160, 160)) * 0.3
        b = jnp.ones((160, 160)) * 0.7
        result = ms_ssim(a, b)
        assert -0.01 <= result <= 1.01

    def test_returns_jax_scalar(self) -> None:
        img = jnp.ones((160, 160)) * 0.5
        result = ms_ssim(img, img)
        assert isinstance(result, jax.Array)


class TestVendiScore:
    """Tests for vendi_score."""

    def test_identical_items(self) -> None:
        # All-ones matrix: all items identical → score = 1.0
        sim = jnp.ones((3, 3))
        result = vendi_score(sim)
        assert result == pytest.approx(1.0, abs=0.1)

    def test_orthogonal_items(self) -> None:
        # Identity matrix: all items orthogonal → score = n
        sim = jnp.eye(5)
        result = vendi_score(sim)
        assert result == pytest.approx(5.0, abs=0.1)

    def test_returns_jax_scalar(self) -> None:
        sim = jnp.eye(3)
        result = vendi_score(sim)
        assert isinstance(result, jax.Array)

    def test_two_items(self) -> None:
        sim = jnp.eye(2)
        result = vendi_score(sim)
        assert result == pytest.approx(2.0, abs=0.1)


class TestImageMetricRegistration:
    """Tests for image metric registration."""

    def test_all_registered(self) -> None:
        registry = MetricRegistry()
        expected = ["psnr", "ssim", "ms_ssim", "vendi_score"]
        for name in expected:
            assert registry.has(name), f"Metric '{name}' not registered"

    def test_image_domain(self) -> None:
        registry = MetricRegistry()
        image_metrics = registry.list_by_domain("image")
        assert len(image_metrics) == 4

    def test_all_direction_higher(self) -> None:
        registry = MetricRegistry()
        for m in registry.list_by_domain("image"):
            assert m.direction == MetricDirection.HIGHER
