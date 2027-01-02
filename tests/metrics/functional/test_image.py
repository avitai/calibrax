"""Tests for image quality metrics."""

from __future__ import annotations

from collections.abc import Callable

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
from tests.metrics._eigh_helpers import (
    eval_with_poison_zero_eigh,
    poison_gpu_allocator_with_nans,
)


def _windowed_components(
    a: jax.Array, b: jax.Array, max_val: jax.Array | float
) -> tuple[jax.Array, jax.Array]:
    """SSIM and its contrast-structure term, from central moments of each 11 x 11 window.

    Wang et al. (2004) eq. 13 with a Gaussian window.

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
    return jnp.mean(luminance * contrast_structure), jnp.mean(contrast_structure)


def _windowed_ssim(a: jax.Array, b: jax.Array, max_val: jax.Array | float) -> jax.Array:
    """The SSIM of :func:`_windowed_components`."""
    return _windowed_components(a, b, max_val)[0]


def _windowed_ms_ssim(a: jax.Array, b: jax.Array, max_val: jax.Array | float) -> jax.Array:
    """Two-scale MS-SSIM with equal powers, from :func:`_windowed_components`."""
    _, contrast_structure = _windowed_components(a, b, max_val)
    half = (a.shape[0] // 2, a.shape[1] // 2)
    coarse_a, coarse_b = (jax.image.resize(x, half, method="bilinear") for x in (a, b))
    return jnp.sqrt(contrast_structure * _windowed_ssim(coarse_a, coarse_b, max_val))


def _offset_pair(offset: float, spread: float, size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Two correlated float32 images with values in ``[offset, offset + spread]``."""
    rng = np.random.default_rng(0)
    target = rng.random((size, size))
    prediction = 0.8 * target + 0.2 * rng.random((size, size))
    return (
        (offset + spread * prediction).astype(np.float32),
        (offset + spread * target).astype(np.float32),
    )


def _assert_matches_float64(
    metric: Callable[..., jax.Array],
    reference: Callable[..., jax.Array],
    *images: np.ndarray,
    what: str,
) -> None:
    """Hold ``metric`` on float32 images, eager and compiled, to ``reference`` in float64.

    The bound is LAPACK's threshold times the condition number of ``reference`` at the images, so
    it allows the error of rounding the inputs and refuses error the formula itself adds.
    """
    wide = [np.asarray(image, dtype=np.float64) for image in images]
    condition = mixed_condition_number(reference, *wide)
    with jax.enable_x64(True):
        expected = np.asarray(reference(*(jnp.asarray(image) for image in wide)))
    assert_forward_error(metric(*images), expected, condition=condition, what=what)
    assert_forward_error(
        jax.jit(metric)(*images), expected, condition=condition, what=f"compiled {what}"
    )


# (offset, spread): values that are large compared with how much they vary.
OFFSETS = [(0.0, 1.0), (0.9, 0.01), (280.0, 5.0), (1000.0, 1.0), (-1e5, 10.0)]


class TestSSIMOnOffsetImages:
    """The local variances keep their digits when an image's mean is far from zero."""

    @pytest.mark.parametrize(("offset", "spread"), OFFSETS)
    def test_ssim_matches_the_float64_reference(self, offset: float, spread: float) -> None:
        _assert_matches_float64(
            lambda a, b: ssim(a, b, max_val=spread),
            lambda a, b: _windowed_ssim(a, b, spread),
            *_offset_pair(offset, spread),
            what="ssim",
        )

    @pytest.mark.parametrize(("offset", "spread"), OFFSETS)
    def test_ms_ssim_matches_the_float64_reference(self, offset: float, spread: float) -> None:
        _assert_matches_float64(
            lambda a, b: ms_ssim(a, b, max_val=spread, power_factors=(0.5, 0.5)),
            lambda a, b: _windowed_ms_ssim(a, b, spread),
            *_offset_pair(offset, spread),
            what="ms_ssim",
        )

    @pytest.mark.parametrize(("offset", "spread"), OFFSETS)
    def test_the_gradient_matches_the_float64_reference(self, offset: float, spread: float) -> None:
        _assert_matches_float64(
            jax.grad(lambda a, b: ssim(a, b, max_val=spread)),
            jax.grad(lambda a, b: _windowed_ssim(a, b, spread)),
            *_offset_pair(offset, spread, size=16),
            what="ssim gradient",
        )

    def test_batched_images_and_channels_keep_their_own_offset(self) -> None:
        """``vmap``, ``scan`` and the channel axis shift each image by its own mean."""
        pairs = [_offset_pair(offset, 5.0) for offset in (0.0, 280.0, 1e5)]
        predictions, targets = (np.stack(images) for images in zip(*pairs, strict=True))

        def metric(a: jax.Array, b: jax.Array) -> jax.Array:
            return ssim(a, b, max_val=5.0)

        def reference(a: jax.Array, b: jax.Array) -> jax.Array:
            return jax.vmap(lambda x, y: _windowed_ssim(x, y, 5.0))(a, b)

        def scanned(a: jax.Array, b: jax.Array) -> jax.Array:
            return jax.lax.scan(lambda carry, pair: (carry, metric(*pair)), None, (a, b))[1]

        _assert_matches_float64(
            jax.vmap(metric), reference, predictions, targets, what="vmapped ssim"
        )
        _assert_matches_float64(scanned, reference, predictions, targets, what="scanned ssim")
        _assert_matches_float64(
            lambda a, b: metric(jnp.moveaxis(a, 0, -1), jnp.moveaxis(b, 0, -1)),
            lambda a, b: jnp.mean(reference(a, b)),
            predictions,
            targets,
            what="multichannel ssim",
        )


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

    def test_zero_40x40_similarity_matrix_is_one_and_zero_eigh_safe(self) -> None:
        """All-zero 40x40 similarity matrix returns exact 1.0 and never passes zero to eigh."""
        zeros = jnp.zeros((40, 40), dtype=jnp.float32)

        for fn in (vendi_score, jax.jit(vendi_score)):
            assert float(fn(zeros)) == 1.0

        grad_zero = jax.jit(jax.grad(vendi_score))(zeros)
        assert bool(jnp.all(jnp.isfinite(grad_zero)))

        guarded, eigh_calls = eval_with_poison_zero_eigh(vendi_score, zeros)
        assert eigh_calls == 1
        assert float(guarded) == 1.0

    @pytest.mark.gpu
    @pytest.mark.skipif(
        jax.default_backend() != "gpu",
        reason="cuSOLVER syevd workspace NaN reproduction requires a GPU backend",
    )
    def test_zero_40x40_similarity_matrix_gpu_after_nan_filled_memory(self) -> None:
        """All-zero 40x40 similarity matrix stays 1.0 on GPU after NaN-filled allocator memory."""
        zeros = jnp.zeros((40, 40), dtype=jnp.float32)
        jit_vendi = jax.jit(vendi_score)
        for _ in range(6):
            poison_gpu_allocator_with_nans()
            score = jit_vendi(zeros).block_until_ready()
            assert bool(jnp.isfinite(score))
            assert float(score) == 1.0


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
