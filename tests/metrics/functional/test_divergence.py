"""Tests for divergence metrics."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, cast

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from scipy import stats
from scipy.spatial.distance import cdist
from substrax.solver import is_successful, Status
from substrax.testing import TraceCounter
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.core.models import MetricDirection
from calibrax.metrics import MetricRegistry
from calibrax.metrics.functional import (
    sinkhorn_plan as functional_sinkhorn_plan,
    SinkhornResult as FunctionalSinkhornResult,
)
from calibrax.metrics.functional.divergence import (
    _default_sinkhorn_threshold,
    _sinkhorn_plan_implicit_core,
    bregman_divergence,
    chi_squared_divergence,
    energy_distance,
    f_divergence,
    hellinger_distance,
    js_divergence,
    kl_divergence,
    kolmogorov_smirnov_distance,
    mmd,
    MMD_REGISTRY_KERNEL,
    mmd_squared_unbiased,
    renyi_divergence,
    reverse_kl_divergence,
    sinkhorn_divergence,
    sinkhorn_plan,
    SinkhornResult,
    sliced_wasserstein,
    SLICED_WASSERSTEIN_REGISTRY_SEED,
    total_variation,
    wasserstein_1d,
)
from calibrax.metrics.kernels import GaussianKernel, LaplaceKernel


class TestKLDivergence:
    """Tests for kl_divergence."""

    def test_identical_distributions(self) -> None:
        p = jnp.array([0.25, 0.25, 0.25, 0.25])
        assert kl_divergence(p, p) == pytest.approx(0.0, abs=1e-5)

    def test_known_value(self) -> None:
        p = jnp.array([0.5, 0.5])
        q = jnp.array([0.25, 0.75])
        # KL = 0.5*log(0.5/0.25) + 0.5*log(0.5/0.75)
        expected = 0.5 * jnp.log(2.0) + 0.5 * jnp.log(2.0 / 3.0)
        assert kl_divergence(p, q) == pytest.approx(float(expected), abs=1e-4)

    def test_non_negative(self) -> None:
        p = jnp.array([0.3, 0.7])
        q = jnp.array([0.6, 0.4])
        assert kl_divergence(p, q) >= -1e-6

    def test_handles_zero_probabilities(self) -> None:
        p = jnp.array([0.0, 1.0])
        q = jnp.array([0.5, 0.5])
        result = kl_divergence(p, q)
        assert jnp.isfinite(result)

    def test_asymmetric(self) -> None:
        p = jnp.array([0.3, 0.7])
        q = jnp.array([0.6, 0.4])
        assert kl_divergence(p, q) != pytest.approx(kl_divergence(q, p), abs=1e-3)

    def test_returns_jax_scalar(self) -> None:
        p = jnp.array([0.5, 0.5])
        result = kl_divergence(p, p)
        assert isinstance(result, jax.Array)


class TestReverseKLDivergence:
    """Tests for reverse_kl_divergence."""

    def test_identical(self) -> None:
        p = jnp.array([0.5, 0.5])
        assert reverse_kl_divergence(p, p) == pytest.approx(0.0, abs=1e-5)

    def test_delegates_to_kl(self) -> None:
        p = jnp.array([0.3, 0.7])
        q = jnp.array([0.6, 0.4])
        assert reverse_kl_divergence(p, q) == pytest.approx(kl_divergence(q, p), abs=1e-6)

    def test_asymmetric(self) -> None:
        p = jnp.array([0.3, 0.7])
        q = jnp.array([0.6, 0.4])
        assert reverse_kl_divergence(p, q) != pytest.approx(kl_divergence(p, q), abs=1e-3)


class TestJSDivergence:
    """Tests for js_divergence."""

    def test_identical_distributions(self) -> None:
        p = jnp.array([0.5, 0.5])
        assert js_divergence(p, p) == pytest.approx(0.0, abs=1e-5)

    def test_symmetric(self) -> None:
        p = jnp.array([0.3, 0.7])
        q = jnp.array([0.6, 0.4])
        assert js_divergence(p, q) == pytest.approx(js_divergence(q, p), abs=1e-6)

    def test_bounded(self) -> None:
        p = jnp.array([1.0, 0.0])
        q = jnp.array([0.0, 1.0])
        result = js_divergence(p, q)
        assert 0.0 <= result <= float(jnp.log(2.0)) + 1e-5

    def test_known_value(self) -> None:
        p = jnp.array([0.5, 0.5])
        q = jnp.array([0.5, 0.5])
        assert js_divergence(p, q) == pytest.approx(0.0, abs=1e-5)

    def test_returns_jax_scalar(self) -> None:
        p = jnp.array([0.5, 0.5])
        result = js_divergence(p, p)
        assert isinstance(result, jax.Array)


class TestTotalVariation:
    """Tests for total_variation."""

    def test_identical(self) -> None:
        p = jnp.array([0.5, 0.5])
        assert total_variation(p, p) == pytest.approx(0.0, abs=1e-6)

    def test_disjoint(self) -> None:
        p = jnp.array([1.0, 0.0])
        q = jnp.array([0.0, 1.0])
        assert total_variation(p, q) == pytest.approx(1.0, abs=1e-6)

    def test_symmetric(self) -> None:
        p = jnp.array([0.3, 0.7])
        q = jnp.array([0.6, 0.4])
        assert total_variation(p, q) == pytest.approx(total_variation(q, p), abs=1e-6)

    def test_bounded(self) -> None:
        p = jnp.array([0.2, 0.3, 0.5])
        q = jnp.array([0.4, 0.1, 0.5])
        result = total_variation(p, q)
        assert 0.0 <= result <= 1.0 + 1e-6

    def test_returns_jax_scalar(self) -> None:
        p = jnp.array([0.5, 0.5])
        result = total_variation(p, p)
        assert isinstance(result, jax.Array)


class TestHellingerDistance:
    """Tests for hellinger_distance."""

    def test_identical(self) -> None:
        p = jnp.array([0.5, 0.5])
        assert hellinger_distance(p, p) == pytest.approx(0.0, abs=1e-5)

    def test_disjoint(self) -> None:
        p = jnp.array([1.0, 0.0])
        q = jnp.array([0.0, 1.0])
        assert hellinger_distance(p, q) == pytest.approx(1.0, abs=1e-5)

    def test_symmetric(self) -> None:
        p = jnp.array([0.3, 0.7])
        q = jnp.array([0.6, 0.4])
        assert hellinger_distance(p, q) == pytest.approx(hellinger_distance(q, p), abs=1e-6)

    def test_bounded(self) -> None:
        p = jnp.array([0.2, 0.3, 0.5])
        q = jnp.array([0.4, 0.1, 0.5])
        result = hellinger_distance(p, q)
        assert 0.0 <= result <= 1.0 + 1e-6

    def test_pinsker_inequality(self) -> None:
        # TV <= sqrt(2) * H
        p = jnp.array([0.3, 0.7])
        q = jnp.array([0.6, 0.4])
        tv = total_variation(p, q)
        h = hellinger_distance(p, q)
        assert tv <= jnp.sqrt(2.0) * h + 1e-5


class TestChiSquaredDivergence:
    """Tests for chi_squared_divergence."""

    def test_identical(self) -> None:
        p = jnp.array([0.5, 0.5])
        assert chi_squared_divergence(p, p) == pytest.approx(0.0, abs=1e-5)

    def test_known_value(self) -> None:
        p = jnp.array([0.6, 0.4])
        q = jnp.array([0.5, 0.5])
        # (0.1^2)/0.5 + (0.1^2)/0.5 = 0.02 + 0.02 = 0.04
        assert chi_squared_divergence(p, q) == pytest.approx(0.04, abs=1e-4)

    def test_non_negative(self) -> None:
        p = jnp.array([0.3, 0.7])
        q = jnp.array([0.6, 0.4])
        assert chi_squared_divergence(p, q) >= -1e-6


class TestRenyiDivergence:
    """Tests for renyi_divergence."""

    def test_identical(self) -> None:
        p = jnp.array([0.5, 0.5])
        assert renyi_divergence(p, p) == pytest.approx(0.0, abs=1e-4)

    def test_alpha_near_1_approaches_kl(self) -> None:
        p = jnp.array([0.3, 0.7])
        q = jnp.array([0.6, 0.4])
        kl = kl_divergence(p, q)
        renyi = renyi_divergence(p, q, alpha=0.999)
        assert renyi == pytest.approx(kl, abs=0.05)

    def test_non_negative(self) -> None:
        p = jnp.array([0.3, 0.7])
        q = jnp.array([0.6, 0.4])
        assert renyi_divergence(p, q, alpha=2.0) >= -1e-6

    def test_alpha_1_raises(self) -> None:
        p = jnp.array([0.5, 0.5])
        with pytest.raises(ValueError, match=r"alpha=1\.0"):
            renyi_divergence(p, p, alpha=1.0)


class TestFDivergence:
    """Tests for f_divergence."""

    def test_kl_via_generator(self) -> None:
        # f(u) = u * log(u) reproduces KL
        p = jnp.array([0.3, 0.7])
        q = jnp.array([0.6, 0.4])

        def kl_generator(u: jax.Array) -> jax.Array:
            return u * jnp.log(jnp.maximum(u, 1e-8))

        f_div = f_divergence(p, q, generator=kl_generator)
        kl = kl_divergence(p, q)
        assert f_div == pytest.approx(kl, abs=0.05)

    def test_tv_via_generator(self) -> None:
        p = jnp.array([0.3, 0.7])
        q = jnp.array([0.6, 0.4])

        def tv_generator(u: jax.Array) -> jax.Array:
            return 0.5 * jnp.abs(u - 1.0)

        f_div = f_divergence(p, q, generator=tv_generator)
        tv = total_variation(p, q)
        assert f_div == pytest.approx(tv, abs=1e-4)

    def test_custom_generator(self) -> None:
        p = jnp.array([0.5, 0.5])

        def custom_f(u: jax.Array) -> jax.Array:
            return (u - 1.0) ** 2

        result = f_divergence(p, p, generator=custom_f)
        assert result == pytest.approx(0.0, abs=1e-5)


class TestWasserstein1D:
    """Tests for wasserstein_1d."""

    def test_identical_samples(self) -> None:
        p = jnp.array([1.0, 2.0, 3.0])
        assert wasserstein_1d(p, p) == pytest.approx(0.0, abs=1e-6)

    def test_known_shift(self) -> None:
        p = jnp.array([1.0, 2.0, 3.0])
        q = jnp.array([2.0, 3.0, 4.0])
        assert wasserstein_1d(p, q) == pytest.approx(1.0, abs=1e-5)

    def test_non_negative(self) -> None:
        p = jnp.array([1.0, 3.0, 5.0])
        q = jnp.array([2.0, 4.0, 6.0])
        assert wasserstein_1d(p, q) >= -1e-6

    def test_returns_jax_scalar(self) -> None:
        p = jnp.array([1.0, 2.0])
        result = wasserstein_1d(p, p)
        assert isinstance(result, jax.Array)


def _gaussian_gram(a: np.ndarray, b: np.ndarray, bandwidth: float) -> tuple[np.ndarray, float]:
    """The Gaussian Gram matrix in float64 and the condition of one entry.

    ``exp(-s)`` passes on ``s``'s relative error multiplied by ``s``; ``s`` sums ``d`` squares,
    each rounded about three times, so an entry carries about ``(d + 4) s u``.
    """
    exponent = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1) / (2.0 * bandwidth**2)
    return np.exp(-exponent), 1.0 + (a.shape[1] + 4) * float(np.max(exponent))


def _laplace_gram(a: np.ndarray, b: np.ndarray, bandwidth: float) -> tuple[np.ndarray, float]:
    """The Laplace Gram matrix in float64 and the condition of one entry, as above."""
    exponent = np.sum(np.abs(a[:, None, :] - b[None, :, :]), axis=-1) / bandwidth
    return np.exp(-exponent), 1.0 + (a.shape[1] + 3) * float(np.max(exponent))


_GRAMS = {
    "gaussian": (_gaussian_gram, GaussianKernel(bandwidth=1.5)),
    "laplace": (_laplace_gram, LaplaceKernel(bandwidth=1.5)),
}


def _mmd_squared_reference(
    x: np.ndarray,
    y: np.ndarray,
    gram: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, float]],
    *,
    a: np.ndarray | None = None,
    b: np.ndarray | None = None,
    unbiased: bool = False,
) -> tuple[float, float]:
    """Weighted ``MMD^2`` in float64, and the condition of evaluating it in working precision.

    ``MMD^2 = A + B - 2C`` with ``A = a^T K_xx a``, ``B = b^T K_yy b``, ``C = a^T K_xy b``, the
    weights normalised to sum 1. The unbiased form drops the diagonals of ``K_xx`` and ``K_yy``
    and divides ``A`` and ``B`` by ``sum_{i != j} a_i a_j = 1 - sum a_i^2``, which makes each an
    unbiased estimate of its kernel mean for fixed weights.

    The quadratic forms are dot products of non-negative terms, each within ``(k + 2(n + m)) u``
    of its value (Higham 2002, eq. 3.5, with ``k`` the condition of one kernel entry), and the
    sum ``A + B - 2C`` cancels, so the condition is ``(|A| + |B| + 2|C|) / |MMD^2|`` times that.
    """
    n, m = len(x), len(y)
    a_norm = np.full(n, 1.0 / n) if a is None else a / a.sum()
    b_norm = np.full(m, 1.0 / m) if b is None else b / b.sum()
    (kxx, cxx), (kyy, cyy), (kxy, cxy) = gram(x, x), gram(y, y), gram(x, y)
    if unbiased:
        np.fill_diagonal(kxx, 0.0)
        np.fill_diagonal(kyy, 0.0)
    within_x = float(a_norm @ kxx @ a_norm) / ((1.0 - float(a_norm @ a_norm)) if unbiased else 1.0)
    within_y = float(b_norm @ kyy @ b_norm) / ((1.0 - float(b_norm @ b_norm)) if unbiased else 1.0)
    between = float(a_norm @ kxy @ b_norm)
    value = within_x + within_y - 2.0 * between
    magnitude = abs(within_x) + abs(within_y) + 2.0 * abs(between)
    condition = magnitude / abs(value) * (max(cxx, cyy, cxy) + 2.0 * (n + m))
    return value, condition


class TestMMD:
    """``mmd``: Gretton et al. (2012) eq. 5, the RKHS distance between weighted mean embeddings."""

    _X = np.random.default_rng(0).normal(size=(40, 3))
    _Y = np.random.default_rng(1).normal(size=(30, 3)) + 0.4

    @pytest.mark.parametrize("name", sorted(_GRAMS))
    def test_is_the_biased_statistic(self, name: str) -> None:
        gram, kernel = _GRAMS[name]
        squared, condition = _mmd_squared_reference(self._X, self._Y, lambda u, v: gram(u, v, 1.5))

        value = mmd(
            jnp.asarray(self._X, jnp.float32), jnp.asarray(self._Y, jnp.float32), kernel=kernel
        )

        # The root halves the relative error of its radicand.
        assert_forward_error(value, np.sqrt(squared), condition=condition / 2.0, what=f"{name} mmd")

    def test_weights_give_the_weighted_statistic(self) -> None:
        """Weights need not sum to 1; each side is normalised."""
        rng = np.random.default_rng(2)
        a, b = rng.uniform(0.5, 3.0, size=40), rng.uniform(0.5, 3.0, size=30)
        squared, condition = _mmd_squared_reference(
            self._X, self._Y, lambda u, v: _gaussian_gram(u, v, 1.5), a=a, b=b
        )

        value = mmd(
            jnp.asarray(self._X, jnp.float32),
            jnp.asarray(self._Y, jnp.float32),
            kernel=GaussianKernel(bandwidth=1.5),
            a=jnp.asarray(a, jnp.float32),
            b=jnp.asarray(b, jnp.float32),
        )

        assert_forward_error(
            value, np.sqrt(squared), condition=condition / 2.0, what="weighted mmd"
        )

    def test_zero_weights_drop_samples(self) -> None:
        """A 0/1 mask as weights is the statistic of the kept samples, at a fixed shape."""
        keep_x, keep_y = np.arange(40) % 3 != 0, np.arange(30) % 2 == 0
        squared, condition = _mmd_squared_reference(
            self._X[keep_x], self._Y[keep_y], lambda u, v: _gaussian_gram(u, v, 1.5)
        )

        value = mmd(
            jnp.asarray(self._X, jnp.float32),
            jnp.asarray(self._Y, jnp.float32),
            kernel=GaussianKernel(bandwidth=1.5),
            a=jnp.asarray(keep_x, jnp.float32),
            b=jnp.asarray(keep_y, jnp.float32),
        )

        assert_forward_error(value, np.sqrt(squared), condition=condition / 2.0, what="masked mmd")

    def test_unit_weights_are_the_unweighted_statistic(self) -> None:
        x, y = jnp.asarray(self._X, jnp.float32), jnp.asarray(self._Y, jnp.float32)
        kernel = GaussianKernel(bandwidth=1.5)
        weighted = mmd(x, y, kernel=kernel, a=jnp.ones(40), b=jnp.ones(30))
        assert jnp.array_equal(weighted, mmd(x, y, kernel=kernel))

    def test_identical_samples_are_at_distance_zero(self) -> None:
        """``A``, ``B`` and ``C`` are the same computation, so ``A + B - 2C`` is exactly 0."""
        x = jnp.asarray(self._X, jnp.float32)
        assert float(mmd(x, x, kernel=GaussianKernel(bandwidth=1.0))) == 0.0

    def test_symmetric(self) -> None:
        x, y = jnp.asarray(self._X, jnp.float32), jnp.asarray(self._Y, jnp.float32)
        kernel = GaussianKernel(bandwidth=1.5)
        squared, condition = _mmd_squared_reference(
            self._Y, self._X, lambda u, v: _gaussian_gram(u, v, 1.5)
        )
        assert_forward_error(
            mmd(y, x, kernel=kernel), np.sqrt(squared), condition=condition / 2.0, what="mmd(y, x)"
        )
        assert_forward_error(
            mmd(x, y, kernel=kernel), np.sqrt(squared), condition=condition / 2.0, what="mmd(x, y)"
        )

    def test_the_gradient_is_the_kernel_mean_difference(self) -> None:
        """``d MMD^2 / d x_i = 2 a_i (sum_j a_j g(x_i, x_j) - sum_j b_j g(x_i, y_j))``.

        ``g(u, v) = -k(u, v) (u - v) / bandwidth^2`` is the Gaussian kernel's derivative in its
        first argument; the two sums cancel, so the condition is their magnitude over the result.
        """
        bandwidth = 1.5
        a = np.full(40, 1.0 / 40)
        b = np.full(30, 1.0 / 30)

        def pull(points: np.ndarray, weights: np.ndarray) -> np.ndarray:
            diff = self._X[:, None, :] - points[None, :, :]
            kernel = np.exp(-np.sum(diff**2, axis=-1) / (2.0 * bandwidth**2))
            return np.einsum("ij,ijd,j->id", kernel, -diff / bandwidth**2, weights)

        within, between = pull(self._X, a), pull(self._Y, b)
        expected = 2.0 * a[:, None] * (within - between)
        magnitude = 2.0 * a[:, None] * (np.abs(within) + np.abs(between))
        _, entry_condition = _gaussian_gram(self._X, self._Y, bandwidth)
        condition = float(np.max(magnitude) / np.max(np.abs(expected))) * (
            entry_condition + 2.0 * (40 + 30)
        )

        gradient = jax.jit(
            jax.grad(
                lambda x: jnp.square(
                    mmd(
                        x,
                        jnp.asarray(self._Y, jnp.float32),
                        kernel=GaussianKernel(bandwidth=bandwidth),
                    )
                )
            )
        )(jnp.asarray(self._X, jnp.float32))

        assert_forward_error(gradient, expected, condition=condition, what="d mmd^2 / d x")

    def test_vmap_over_bandwidths_gives_each_bandwidths_statistic(self) -> None:
        """One trace serves every bandwidth; under ``vmap`` the quadratic forms are batched
        products, whose summation order differs from the unbatched call, so each value is held
        to the float64 reference rather than to the unbatched result's bits.
        """
        x, y = jnp.asarray(self._X, jnp.float32), jnp.asarray(self._Y, jnp.float32)
        bandwidths = (0.5, 1.5, 4.0)

        batched = jax.jit(jax.vmap(lambda h: mmd(x, y, kernel=GaussianKernel(bandwidth=h))))(
            jnp.asarray(bandwidths, jnp.float32)
        )

        for bandwidth, value in zip(bandwidths, batched, strict=True):
            squared, condition = _mmd_squared_reference(
                self._X, self._Y, lambda u, v, h=bandwidth: _gaussian_gram(u, v, h)
            )
            assert_forward_error(
                value, np.sqrt(squared), condition=condition / 2.0, what=f"vmapped mmd, {bandwidth}"
            )

    def test_float64_samples_stay_float64_and_half_precision_is_promoted(self) -> None:
        kernel = GaussianKernel(bandwidth=1.0)
        with jax.enable_x64(True):
            assert (
                mmd(jnp.asarray(self._X), jnp.asarray(self._Y), kernel=kernel).dtype == jnp.float64
            )
        half = mmd(
            jnp.asarray(self._X, jnp.bfloat16), jnp.asarray(self._Y, jnp.bfloat16), kernel=kernel
        )
        assert half.dtype == jnp.float32

    @pytest.mark.parametrize(("a", "b"), [(np.ones(39), None), (None, np.ones((30, 1)))])
    def test_weights_of_the_wrong_shape_are_refused(
        self, a: np.ndarray | None, b: np.ndarray | None
    ) -> None:
        with pytest.raises(ValueError, match="weights"):
            mmd(self._X, self._Y, kernel=GaussianKernel(bandwidth=1.0), a=a, b=b)

    def test_the_registry_entry_uses_the_registry_kernel(self) -> None:
        x, y = jnp.asarray(self._X, jnp.float32), jnp.asarray(self._Y, jnp.float32)
        entry = MetricRegistry().get("mmd")
        assert entry.fn is not None
        assert jnp.array_equal(entry.fn(x, y), mmd(x, y, kernel=MMD_REGISTRY_KERNEL))


class TestMMDSquaredUnbiased:
    """``mmd_squared_unbiased``: Gretton et al. (2012) Lemma 6, the U-statistic MMD^2_u."""

    def test_is_the_unbiased_statistic(self) -> None:
        x, y = TestMMD._X, TestMMD._Y
        expected, condition = _mmd_squared_reference(
            x, y, lambda u, v: _gaussian_gram(u, v, 1.0), unbiased=True
        )

        value = mmd_squared_unbiased(
            jnp.asarray(x, jnp.float32),
            jnp.asarray(y, jnp.float32),
            kernel=GaussianKernel(bandwidth=1.0),
        )

        assert_forward_error(value, expected, condition=condition, what="mmd_squared_unbiased")

    def test_weights_give_the_weighted_u_statistic(self) -> None:
        rng = np.random.default_rng(3)
        a, b = rng.uniform(0.5, 3.0, size=40), rng.uniform(0.5, 3.0, size=30)
        expected, condition = _mmd_squared_reference(
            TestMMD._X, TestMMD._Y, lambda u, v: _gaussian_gram(u, v, 1.0), a=a, b=b, unbiased=True
        )

        value = mmd_squared_unbiased(
            jnp.asarray(TestMMD._X, jnp.float32),
            jnp.asarray(TestMMD._Y, jnp.float32),
            kernel=GaussianKernel(bandwidth=1.0),
            a=jnp.asarray(a, jnp.float32),
            b=jnp.asarray(b, jnp.float32),
        )

        assert_forward_error(value, expected, condition=condition, what="weighted U-statistic")

    def test_zero_weights_drop_samples(self) -> None:
        keep_x, keep_y = np.arange(40) % 3 != 0, np.arange(30) % 2 == 0
        expected, condition = _mmd_squared_reference(
            TestMMD._X[keep_x],
            TestMMD._Y[keep_y],
            lambda u, v: _gaussian_gram(u, v, 1.0),
            unbiased=True,
        )

        value = mmd_squared_unbiased(
            jnp.asarray(TestMMD._X, jnp.float32),
            jnp.asarray(TestMMD._Y, jnp.float32),
            kernel=GaussianKernel(bandwidth=1.0),
            a=jnp.asarray(keep_x, jnp.float32),
            b=jnp.asarray(keep_y, jnp.float32),
        )

        assert_forward_error(value, expected, condition=condition, what="masked U-statistic")

    def test_averages_zero_between_samples_of_one_distribution(self) -> None:
        # Unbiased: over many pairs of samples from one distribution, the mean is 0 within its
        # standard error, and individual values fall below 0 (they are not clamped).
        keys = jax.random.split(jax.random.key(0), 400)
        draws = jax.vmap(lambda k: jax.random.normal(k, (2, 20, 2)))(keys)
        kernel = GaussianKernel(bandwidth=1.0)
        values = jax.vmap(lambda d: mmd_squared_unbiased(d[0], d[1], kernel=kernel))(draws)

        standard_error = float(jnp.std(values)) / np.sqrt(len(values))
        assert abs(float(jnp.mean(values))) < 3.0 * standard_error
        assert float(jnp.min(values)) < 0.0

    def test_needs_two_samples_on_each_side(self) -> None:
        with pytest.raises(ValueError, match="two samples"):
            mmd_squared_unbiased(
                jnp.ones((1, 2)), jnp.ones((3, 2)), kernel=GaussianKernel(bandwidth=1.0)
            )

    def test_the_registry_entry_uses_the_registry_kernel(self) -> None:
        x, y = jnp.asarray(TestMMD._X, jnp.float32), jnp.asarray(TestMMD._Y, jnp.float32)
        entry = MetricRegistry().get("mmd_squared_unbiased")
        assert entry.fn is not None
        assert jnp.array_equal(
            entry.fn(x, y), mmd_squared_unbiased(x, y, kernel=MMD_REGISTRY_KERNEL)
        )


class TestSinkhornDivergence:
    """Tests for sinkhorn_divergence."""

    def test_identical_samples(self) -> None:
        x = jnp.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        assert float(sinkhorn_divergence(x, x)) == pytest.approx(0.0, abs=1e-6)

    def test_well_separated_clouds_at_small_regularization(self) -> None:
        # eps = 0.001 against costs near 200: exp(-C / eps) underflows, the log domain does not.
        x = jnp.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        y = x + 10.0
        result = sinkhorn_divergence(x, y, regularization=0.001)
        # A translation by t moves every point |t|^2 = 200 in squared Euclidean cost.
        assert float(result) == pytest.approx(200.0, rel=1e-3)

    def test_symmetric(self) -> None:
        x = jnp.array([[0.0], [1.0]])
        y = jnp.array([[2.0], [3.0]])
        assert float(sinkhorn_divergence(x, y)) == pytest.approx(
            float(sinkhorn_divergence(y, x)), abs=1e-5
        )

    def test_matches_ott_jax(self) -> None:
        # OTT-JAX 0.6.0's sinkhorn_divergence on these clouds (threshold 1e-6): 1.5737164 at
        # eps = 0.1 and 1.1528621 at eps = 1.0.
        x = jax.random.normal(jax.random.key(0), (32, 3))
        y = jax.random.normal(jax.random.key(1), (32, 3)) + 0.5

        for eps, reference in ((0.1, 1.5737164), (1.0, 1.1528621)):
            value = sinkhorn_divergence(x, y, regularization=eps, threshold=1e-6)
            assert float(value) == pytest.approx(reference, abs=5e-6)

    def test_reverse_mode_gradient_under_jit(self) -> None:
        x = jax.random.normal(jax.random.key(0), (16, 2))
        y = jax.random.normal(jax.random.key(1), (16, 2)) + 1.0

        gradient = jax.jit(jax.grad(sinkhorn_divergence))(x, y)

        assert bool(jnp.all(jnp.isfinite(gradient)))
        # Moving x toward y lowers the divergence: the gradient points away from y.
        assert float(jnp.sum(gradient * (y.mean(0) - x.mean(0)))) < 0

    def test_returns_jax_scalar(self) -> None:
        x = jnp.array([[0.0], [1.0]])
        result = sinkhorn_divergence(x, x)
        assert isinstance(result, jax.Array)


def _np_sinkhorn_scaling_64(
    cost: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    *,
    epsilon: float,
    num_iters: int,
) -> np.ndarray:
    """Independent float64 primal matrix-scaling Sinkhorn-Knopp reference."""
    kernel = np.exp(-cost / epsilon)
    u = np.ones_like(a, dtype=np.float64)
    v = np.ones_like(b, dtype=np.float64)
    for _ in range(num_iters):
        u = a / (kernel @ v)
        v = b / (kernel.T @ u)
    return u[:, None] * kernel * v[None, :]


class TestSinkhornPlan:
    """Tests for sinkhorn_plan log-domain entropic optimal transport coupling."""

    def test_re_exported_at_functional_surface_and_not_in_scalar_registry(self) -> None:
        assert functional_sinkhorn_plan is sinkhorn_plan
        assert FunctionalSinkhornResult is SinkhornResult
        assert not MetricRegistry().has("sinkhorn_plan")

    def test_uniform_and_nonuniform_marginals_match_matrix_scaling_reference(self) -> None:
        rng = np.random.default_rng(42)
        cost_np = rng.uniform(0.1, 1.5, size=(5, 7))
        a_np = np.array([0.10, 0.25, 0.15, 0.30, 0.20], dtype=np.float64)
        b_np = np.array([0.05, 0.20, 0.15, 0.10, 0.25, 0.15, 0.10], dtype=np.float64)

        with jax.enable_x64(True):
            cost64 = jnp.asarray(cost_np, dtype=jnp.float64)
            a64 = jnp.asarray(a_np, dtype=jnp.float64)
            b64 = jnp.asarray(b_np, dtype=jnp.float64)

            res_uni = sinkhorn_plan(cost64, regularization=0.2, max_iter=400, threshold=1e-14)
            assert isinstance(res_uni, SinkhornResult)
            plan_uni, err_uni, conv_uni, status_uni = res_uni
            assert plan_uni.dtype == jnp.float64
            assert err_uni.dtype == jnp.float64
            assert status_uni.dtype == jnp.int32
            assert int(status_uni) == int(Status.SUCCESS)
            assert bool(conv_uni) == bool(is_successful(status_uni))
            assert bool(conv_uni)
            chex.assert_tree_all_finite((plan_uni, err_uni))
            assert_forward_error(
                jnp.sum(plan_uni, axis=1),
                jnp.full((5,), 1.0 / 5.0, dtype=jnp.float64),
                condition=1.0,
                what="uniform row marginals",
            )
            assert_forward_error(
                jnp.sum(plan_uni, axis=0),
                jnp.full((7,), 1.0 / 7.0, dtype=jnp.float64),
                condition=1.0,
                what="uniform col marginals",
            )

            res64 = sinkhorn_plan(
                cost64, a64, b64, regularization=0.2, max_iter=400, threshold=1e-14
            )
            assert bool(res64.converged)
            assert int(res64.status) == int(Status.SUCCESS)
            ref64 = _np_sinkhorn_scaling_64(cost_np, a_np, b_np, epsilon=0.2, num_iters=400)
            k_plan = mixed_condition_number(
                lambda c, mu, nu: (
                    sinkhorn_plan(c, mu, nu, regularization=0.2, max_iter=400, threshold=1e-12).plan
                ),
                cost64,
                a64,
                b64,
            )
            chex.assert_tree_all_finite(res64.plan)
            assert_forward_error(res64.plan, ref64, condition=k_plan, what="float64 sinkhorn_plan")

        res32 = sinkhorn_plan(
            jnp.asarray(cost_np, dtype=jnp.float32),
            jnp.asarray(a_np, dtype=jnp.float32),
            jnp.asarray(b_np, dtype=jnp.float32),
            regularization=0.2,
            max_iter=400,
            threshold=1e-6,
        )
        assert res32.plan.dtype == jnp.float32
        assert bool(res32.converged)
        assert int(res32.status) == int(Status.SUCCESS)
        chex.assert_tree_all_finite(res32.plan)
        assert_forward_error(res32.plan, ref64, condition=k_plan, what="float32 sinkhorn_plan")

    def test_explicit_float32_stays_float32_under_x64(self) -> None:
        cost32 = jnp.array([[0.1, 0.9], [0.8, 0.2]], dtype=jnp.float32)
        with jax.enable_x64(True):
            out = sinkhorn_plan(cost32, regularization=0.1, max_iter=30)
            assert out.plan.dtype == jnp.float32
            assert out.marginal_error.dtype == jnp.float32

    def test_zero_mass_and_all_zero_marginals_produce_exact_zeros_and_finite_grads(self) -> None:
        cost = jnp.array(
            [[0.1, 1.2, 0.8], [1.5, 0.2, 0.9], [250.0, 0.4, 0.3]],
            dtype=jnp.float32,
        )
        a = jnp.array([0.4, 0.6, 0.0], dtype=jnp.float32)
        b = jnp.array([0.5, 0.0, 0.5], dtype=jnp.float32)

        res = sinkhorn_plan(cost, a, b, regularization=0.1, max_iter=200)
        assert bool(res.converged)
        np.testing.assert_array_equal(np.asarray(res.plan[2, :]), np.zeros(3, dtype=np.float32))
        np.testing.assert_array_equal(np.asarray(res.plan[:, 1]), np.zeros(3, dtype=np.float32))
        assert float(jnp.sum(res.plan)) == pytest.approx(1.0, abs=1e-5)

        g_c, g_a, g_b = jax.grad(
            lambda cc, mu, nu: jnp.sum(
                sinkhorn_plan(cc, mu, nu, regularization=0.1, max_iter=200).plan * cc
            ),
            argnums=(0, 1, 2),
        )(cost, a, b)
        chex.assert_tree_all_finite((g_c, g_a, g_b))

        zero_m = jnp.zeros(3, dtype=jnp.float32)
        empty_plan, empty_err, empty_conv, empty_status = sinkhorn_plan(
            cost, zero_m, zero_m, regularization=0.1, max_iter=20
        )
        assert float(jnp.sum(empty_plan)) == 0.0
        assert float(empty_err) == 0.0
        assert bool(empty_conv)
        assert int(empty_status) == int(Status.SUCCESS)
        g_empty = jax.grad(
            lambda cc: jnp.sum(
                sinkhorn_plan(cc, zero_m, zero_m, regularization=0.1, max_iter=20).plan * cc
            )
        )(cost)
        chex.assert_tree_all_finite(g_empty)

    def test_small_regularization_avoids_primal_kernel_underflow(self) -> None:
        # exp(-200 / 1e-3) underflows to 0 in IEEE float32/float64, whereas log-domain succeeds.
        with jax.enable_x64(True):
            cost64 = jnp.array([[200.0, 220.0], [220.0, 200.0]], dtype=jnp.float64)
            expected64 = 0.5 * jnp.eye(2, dtype=jnp.float64)
            res64 = sinkhorn_plan(cost64, regularization=1e-3, max_iter=50)
            assert bool(res64.converged)
            k_64 = mixed_condition_number(
                lambda c: sinkhorn_plan(c, regularization=1e-3, max_iter=50).plan, cost64
            )
            chex.assert_tree_all_finite(res64.plan)
            assert_forward_error(
                res64.plan,
                expected64,
                condition=k_64,
                what="float64 underflow-regime sinkhorn_plan",
            )

        cost32 = jnp.array([[200.0, 220.0], [220.0, 200.0]], dtype=jnp.float32)
        res32 = sinkhorn_plan(cost32, regularization=1e-3, max_iter=50)
        assert bool(res32.converged)
        chex.assert_tree_all_finite(res32.plan)
        assert_forward_error(
            res32.plan, expected64, condition=k_64, what="float32 underflow-regime sinkhorn_plan"
        )

    def test_batched_3d_matches_per_slice_2d_and_composes_with_jit_and_nnx(self) -> None:
        rng = np.random.default_rng(7)
        cost_b = jnp.asarray(rng.uniform(0.1, 2.0, size=(3, 4, 5)), dtype=jnp.float32)
        a_b = jnp.asarray(
            [[0.25, 0.25, 0.25, 0.25], [0.1, 0.4, 0.2, 0.3], [0.5, 0.0, 0.5, 0.0]],
            dtype=jnp.float32,
        )
        b_shared = jnp.full((5,), 0.2, dtype=jnp.float32)

        batched, batched_err, batched_conv, batched_status = sinkhorn_plan(
            cost_b, a_b, b_shared, regularization=0.15, max_iter=200
        )
        assert batched_err.shape == (3,)
        assert batched_conv.shape == (3,)
        assert batched_status.shape == (3,)
        assert bool(jnp.all(batched_conv))
        assert bool(jnp.all(is_successful(batched_status)))
        assert bool(
            jnp.all(
                batched_err
                <= _default_sinkhorn_threshold(4, 5, jnp.dtype(jnp.float32))
                + 4.0 * float(jnp.finfo(jnp.float32).eps)
            )
        )
        separate = jnp.stack(
            [
                sinkhorn_plan(cost_b[i], a_b[i], b_shared, regularization=0.15, max_iter=200).plan
                for i in range(3)
            ]
        )
        with jax.enable_x64(True):
            cb64 = cost_b.astype(jnp.float64)
            ab64 = a_b.astype(jnp.float64)
            bs64 = b_shared.astype(jnp.float64)
            k_b = mixed_condition_number(
                lambda c, mu, nu: sinkhorn_plan(c, mu, nu, regularization=0.15, max_iter=200).plan,
                cb64,
                ab64,
                bs64,
            )
        chex.assert_tree_all_finite((batched, separate))
        assert_forward_error(
            batched, separate, condition=k_b, what="batched 3D vs per-slice 2D sinkhorn_plan"
        )

        batched_uni = sinkhorn_plan(cost_b, regularization=0.15, max_iter=200)
        assert batched_uni.plan.shape == (3, 4, 5)
        assert bool(jnp.all(batched_uni.converged))

        counter = TraceCounter()
        compiled = jax.jit(
            counter.wrap(sinkhorn_plan),
            static_argnames=("max_iter", "threshold"),
        )
        with counter.expect(new_traces=1):
            compiled(cost_b[0], regularization=0.1, max_iter=200)
        with counter.expect(new_traces=0):
            compiled(cost_b[1], regularization=0.2, max_iter=200)

        class _CostHead(nnx.Module):
            def __init__(self, *, rngs: nnx.Rngs) -> None:
                self.linear = nnx.Linear(3, 4, rngs=rngs)

            def __call__(self, x: jax.Array) -> jax.Array:
                feats = self.linear(x)
                return jnp.sum((feats[:, None, :] - feats[None, :, :]) ** 2, axis=-1)

        head = _CostHead(rngs=nnx.Rngs(0))
        pts = jnp.asarray(rng.standard_normal((4, 3)), dtype=jnp.float32)
        target_plan = jnp.eye(4, dtype=jnp.float32) * 0.25
        val, grads = nnx.jit(
            nnx.value_and_grad(
                lambda m: jnp.sum(
                    (sinkhorn_plan(m(pts), regularization=0.2, max_iter=200).plan - target_plan)
                    ** 2
                )
            )
        )(head)
        chex.assert_tree_all_finite((val, grads))

    def test_gaussian_clouds_converge_to_marginal_threshold_and_report_error(self) -> None:
        rng = np.random.default_rng(2026)
        cx_np = rng.standard_normal((40, 3))
        cy_np = rng.standard_normal((30, 3)) + 0.5
        cloud_x = jnp.asarray(cx_np, dtype=jnp.float32)
        cloud_y = jnp.asarray(cy_np, dtype=jnp.float32)
        cost = jnp.sum((cloud_x[:, None, :] - cloud_y[None, :, :]) ** 2, axis=-1)
        expected_rows = jnp.full((40,), 1.0 / 40.0, dtype=jnp.float32)
        expected_cols = jnp.full((30,), 1.0 / 30.0, dtype=jnp.float32)

        # Default settings (regularization=0.1, max_iter=10_000, threshold=None ->
        # max(1e-6, (2 * (40 + 30) + 30) * u_32)) reach Status.SUCCESS in float32, and an
        # explicit threshold=1e-6 also converges below 1e-6.
        expected_thresh_40_30 = _default_sinkhorn_threshold(40, 30, jnp.dtype(jnp.float32))
        default_plan, default_err, default_conv, default_status = sinkhorn_plan(cost)
        assert bool(default_conv)
        assert int(default_status) == int(Status.SUCCESS)
        assert float(default_err) <= expected_thresh_40_30
        plan_row_err = jnp.sum(jnp.abs(jnp.sum(default_plan, axis=1) - expected_rows))
        u32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        assert (
            abs(float(plan_row_err) - float(default_err))
            <= 30.0 * (float(jnp.max(cost)) / 0.1) * u32
        )
        assert_forward_error(
            jnp.sum(default_plan, axis=0),
            expected_cols,
            condition=float(jnp.max(cost)) / 0.1,
            what="default float32 column marginal",
        )

        for reg in (1.0, 0.1):
            plan_r, err_r, conv_r, status_r = sinkhorn_plan(
                cost, regularization=reg, max_iter=10_000, threshold=1e-6
            )
            assert bool(conv_r)
            assert int(status_r) == int(Status.SUCCESS)
            assert float(err_r) <= 1.0e-6, f"unconverged row marginal at regularization={reg}"
            assert_forward_error(
                jnp.sum(plan_r, axis=0),
                expected_cols,
                condition=max(1.0, float(jnp.max(cost)) / reg),
                what=f"float32 column marginal at reg={reg}",
            )

        # At regularization=0.01 (max(cost)/eps = 3719, spectral gap 1 - lambda_2 = 1.04e-5),
        # float64 reaches <= 1e-5 within max_iter=50_000 while float32 matches the converged
        # float64 coupling within 30 * (max(cost) / eps) * u_32 below threshold=1e-4.
        with jax.enable_x64(True):
            cost64 = jnp.sum(
                (
                    jnp.asarray(cx_np, dtype=jnp.float64)[:, None, :]
                    - jnp.asarray(cy_np, dtype=jnp.float64)[None, :, :]
                )
                ** 2,
                axis=-1,
            )
            plan64_conv, err64_conv, conv64, status64 = sinkhorn_plan(
                cost64,
                regularization=0.01,
                max_iter=50_000,
                threshold=1e-5,
            )
            assert bool(conv64)
            assert int(status64) == int(Status.SUCCESS)
            assert float(err64_conv) <= 1.0e-5
            chex.assert_tree_all_finite(plan64_conv)
            assert_forward_error(
                jnp.sum(plan64_conv, axis=0),
                jnp.full((30,), 1.0 / 30.0, dtype=jnp.float64),
                condition=float(jnp.max(cost64)) / 0.01,
                what="float64 converged column marginal",
            )

        plan32_small, err32_small, conv32_small, status32_small = sinkhorn_plan(
            cost,
            regularization=0.01,
            max_iter=10_000,
            threshold=1e-4,
        )
        assert bool(conv32_small)
        assert int(status32_small) == int(Status.SUCCESS)
        assert float(err32_small) <= 1.0e-4
        chex.assert_tree_all_finite(plan32_small)
        assert_forward_error(
            plan32_small,
            plan64_conv,
            condition=float(jnp.max(cost)) / 0.01,
            what="float32 small-regularization Gaussian Sinkhorn coupling",
        )

        # Capping max_iter=500 reports converged=False (Status.MAX_ITERS) and the non-zero residual.
        _, unconverged_err, unconverged_flag, unconverged_status = sinkhorn_plan(
            cost, regularization=0.01, max_iter=500
        )
        assert not bool(unconverged_flag)
        assert int(unconverged_status) == int(Status.MAX_ITERS)
        assert float(unconverged_err) > 5.0e-2

    def test_python_list_inputs_and_implicit_diff_accuracy_and_constant_memory(self) -> None:
        list_cost: Any = [[0.0, 1.0], [1.0, 0.0]]
        list_a: Any = [0.5, 0.5]
        list_b: Any = [0.5, 0.5]
        assert sinkhorn_plan(list_cost).plan.dtype == jnp.float32
        assert sinkhorn_plan(list_cost, list_a, list_b).plan.dtype == jnp.float32
        with jax.enable_x64(True):
            assert sinkhorn_plan(list_cost, list_a, list_b).plan.dtype == jnp.float64

            rng = np.random.default_rng(19)
            c64 = jnp.asarray(rng.uniform(0.1, 1.5, size=(4, 5)), dtype=jnp.float64)
            a64 = jnp.array([0.2, 0.3, 0.0, 0.5], dtype=jnp.float64)
            b64 = jnp.array([0.1, 0.0, 0.4, 0.2, 0.3], dtype=jnp.float64)
            w64 = jnp.asarray(rng.standard_normal((4, 5)), dtype=jnp.float64)

            def obj_impl(cc: jax.Array, mu: jax.Array, nu: jax.Array) -> jax.Array:
                return jnp.sum(
                    sinkhorn_plan(
                        cc, mu, nu, regularization=0.15, max_iter=1500, threshold=1e-14
                    ).plan
                    * w64
                )

            g_rev = jax.grad(obj_impl, argnums=(0, 1, 2))(c64, a64, b64)
            g_fwd_c = jax.jacfwd(lambda cc: obj_impl(cc, a64, b64))(c64)
            k_gc = mixed_condition_number(
                jax.grad(lambda c_in: obj_impl(c_in, a64, b64)),
                c64,
            )
            chex.assert_tree_all_finite((g_rev, g_fwd_c))
            assert_forward_error(
                g_rev[0], g_fwd_c, condition=k_gc, what="implicit Sinkhorn jacrev vs jacfwd"
            )
            # Dense SVD KKT solution (Cuturi et al. 2022, Section 3.2) on active rows/cols:
            p_conv = sinkhorn_plan(
                c64, a64, b64, regularization=0.15, max_iter=1500, threshold=1e-14
            ).plan
            act_r = np.array([0, 1, 3])
            act_c = np.array([0, 2, 3, 4])
            p_sub = np.asarray(p_conv)[np.ix_(act_r, act_c)]
            w_sub = np.asarray(w64)[np.ix_(act_r, act_c)]
            a_sub = np.asarray(a64)[act_r]
            b_sub = np.asarray(b64)[act_c]
            kkt_mat = np.block(
                [
                    [np.diag(a_sub), p_sub],
                    [p_sub.T, np.diag(b_sub)],
                ]
            )
            rhs_kkt = np.concatenate([(p_sub * w_sub).sum(axis=1), (p_sub * w_sub).sum(axis=0)])
            uv_sol, *_ = np.linalg.lstsq(kkt_mat, rhs_kkt, rcond=None)
            u_kkt, v_kkt = uv_sol[: len(act_r)], uv_sol[len(act_r) :]
            expected_gc_sub = (p_sub / 0.15) * (u_kkt[:, None] + v_kkt[None, :] - w_sub)
            assert_forward_error(
                g_rev[0][jnp.ix_(jnp.asarray(act_r), jnp.asarray(act_c))],
                expected_gc_sub,
                condition=k_gc,
                what="implicit Sinkhorn gradient vs dense SVD KKT system",
            )
            hess_a = jax.hessian(lambda mu: obj_impl(c64, mu, b64))(a64)
            chex.assert_tree_all_finite(hess_a)

        # Reverse-mode XLA temp memory at (2000, 2000) float32 stays O(n * m) independent of
        # max_iter (no per-iteration trajectory storage).
        large_aval = jax.ShapeDtypeStruct((2000, 2000), jnp.float32)
        bwd_ma_20 = (
            jax.jit(jax.grad(lambda cc: jnp.sum(sinkhorn_plan(cc, max_iter=20).plan * cc)))
            .lower(large_aval)
            .compile()
            .memory_analysis()
        )
        bwd_ma_2000 = (
            jax.jit(jax.grad(lambda cc: jnp.sum(sinkhorn_plan(cc, max_iter=2000).plan * cc)))
            .lower(large_aval)
            .compile()
            .memory_analysis()
        )
        assert bwd_ma_20 is not None
        assert bwd_ma_2000 is not None
        assert bwd_ma_2000.temp_size_in_bytes == bwd_ma_20.temp_size_in_bytes

    def test_matches_log_domain_scan_reference_on_shared_fixture(self) -> None:
        """Matches the absorbed-marginal log-domain Sinkhorn recurrence and its gradients."""
        rng = np.random.default_rng(314)
        cost_np = rng.uniform(0.05, 1.8, size=(6, 8))
        a_np = np.array([0.12, 0.18, 0.25, 0.15, 0.10, 0.20], dtype=np.float64)
        b_np = np.array([0.10, 0.15, 0.05, 0.20, 0.12, 0.18, 0.08, 0.12], dtype=np.float64)
        probe_np = rng.standard_normal((6, 8))
        eps = 0.08

        def absorbed_log_domain_scan(
            cost: jax.Array, a_vec: jax.Array, b_vec: jax.Array
        ) -> jax.Array:
            a_eff = (jnp.sum(b_vec) / jnp.sum(a_vec)) * a_vec
            log_a = jnp.log(a_eff)
            log_b = jnp.log(b_vec)
            f0 = jnp.zeros_like(a_vec)
            g0 = jnp.zeros_like(b_vec)

            def step(
                carry: tuple[jax.Array, jax.Array], _idx: jax.Array
            ) -> tuple[tuple[jax.Array, jax.Array], None]:
                _, g_prev = carry
                f_new = eps * log_a - eps * jax.scipy.special.logsumexp(
                    (-cost + g_prev[None, :]) / eps, axis=1
                )
                g_new = eps * log_b - eps * jax.scipy.special.logsumexp(
                    (-cost + f_new[:, None]) / eps, axis=0
                )
                return (f_new, g_new), None

            (f_end, g_end), _ = jax.lax.scan(step, (f0, g0), jnp.arange(200))
            return jnp.exp((f_end[:, None] + g_end[None, :] - cost) / eps)

        with jax.enable_x64(True):
            c64 = jnp.asarray(cost_np, dtype=jnp.float64)
            a64 = jnp.asarray(a_np, dtype=jnp.float64)
            b64 = jnp.asarray(b_np, dtype=jnp.float64)
            w64 = jnp.asarray(probe_np, dtype=jnp.float64)

            ref_plan = absorbed_log_domain_scan(c64, a64, b64)
            got_plan, got_err, got_conv, got_status = sinkhorn_plan(
                c64,
                a64,
                b64,
                regularization=eps,
                max_iter=2000,
                threshold=1e-15,
            )
            assert bool(got_conv)
            assert int(got_status) == int(Status.SUCCESS)
            assert float(got_err) <= 1.0e-15
            k_p = mixed_condition_number(absorbed_log_domain_scan, c64, a64, b64)
            chex.assert_tree_all_finite(got_plan)
            assert_forward_error(
                got_plan, ref_plan, condition=k_p, what="shared-fixture Sinkhorn coupling"
            )

            ref_grads = jax.grad(
                lambda cc, mu, nu: jnp.sum(absorbed_log_domain_scan(cc, mu, nu) * w64),
                argnums=(0, 1, 2),
            )(c64, a64, b64)
            got_grads = jax.grad(
                lambda cc, mu, nu: jnp.sum(
                    sinkhorn_plan(
                        cc, mu, nu, regularization=eps, max_iter=2000, threshold=1e-15
                    ).plan
                    * w64
                ),
                argnums=(0, 1, 2),
            )(c64, a64, b64)
            chex.assert_tree_all_finite(got_grads)
            for idx, label in enumerate(("cost", "marginal a", "marginal b")):
                k_gi = mixed_condition_number(
                    lambda cc, mu, nu, _i=idx: jax.grad(
                        lambda c_, a_, b_: jnp.sum(absorbed_log_domain_scan(c_, a_, b_) * w64),
                        argnums=(0, 1, 2),
                    )(cc, mu, nu)[_i],
                    c64,
                    a64,
                    b64,
                )
                assert_forward_error(
                    got_grads[idx],
                    ref_grads[idx],
                    condition=k_gi,
                    what=f"shared-fixture Sinkhorn {label} gradient",
                )

            # Float32 gradient accuracy against float64 reference (verifying zero ridge bias).
            c32 = c64.astype(jnp.float32)
            a32 = a64.astype(jnp.float32)
            b32 = b64.astype(jnp.float32)
            w32 = w64.astype(jnp.float32)
            grads_32 = jax.grad(
                lambda cc, mu, nu: jnp.sum(
                    sinkhorn_plan(
                        cc, mu, nu, regularization=eps, max_iter=2000, threshold=1e-6
                    ).plan
                    * w32
                ),
                argnums=(0, 1, 2),
            )(c32, a32, b32)
            chex.assert_tree_all_finite(grads_32)
            for idx, label in enumerate(("cost", "marginal a", "marginal b")):
                k_g32 = mixed_condition_number(
                    lambda cc, mu, nu, _i=idx: jax.grad(
                        lambda c_, a_, b_: jnp.sum(absorbed_log_domain_scan(c_, a_, b_) * w64),
                        argnums=(0, 1, 2),
                    )(cc, mu, nu)[_i],
                    c64,
                    a64,
                    b64,
                )
                assert_forward_error(
                    grads_32[idx],
                    ref_grads[idx],
                    condition=k_g32,
                    what=f"float32 Sinkhorn {label} gradient accuracy",
                )

    def test_sinkhorn_divergence_preserves_float64_and_traced_regularization(self) -> None:
        """Unified sinkhorn_divergence preserves float64 under x64 and accepts traced regularization."""
        rng = np.random.default_rng(315)
        pts_x = jnp.asarray(rng.standard_normal((5, 3)), dtype=jnp.float32)
        pts_y = jnp.asarray(rng.standard_normal((5, 3)) + 0.4, dtype=jnp.float32)
        sd_val, sd_gx = jax.value_and_grad(
            lambda xx: sinkhorn_divergence(xx, pts_y, regularization=0.2)
        )(pts_x)
        chex.assert_tree_all_finite((sd_val, sd_gx))
        assert sd_val.dtype == jnp.float32
        with jax.enable_x64(True):
            assert sinkhorn_divergence(pts_x, pts_y, regularization=0.2).dtype == jnp.float32
            sd64 = jax.jit(
                lambda xx, eps: sinkhorn_divergence(
                    xx, pts_y.astype(jnp.float64), regularization=eps
                )
            )(pts_x.astype(jnp.float64), jnp.float64(0.2))
            assert sd64.dtype == jnp.float64
            chex.assert_tree_all_finite(sd64)

    def test_unconverged_solve_refuses_implicit_tangents_with_nan(self) -> None:
        """Exhausting max_iter sets converged=False and poisons JVP, VJP, and Hessian tangents."""
        rng = np.random.default_rng(2026)
        cx = jnp.asarray(rng.standard_normal((40, 3)), dtype=jnp.float32)
        cy = jnp.asarray(rng.standard_normal((30, 3)) + 0.5, dtype=jnp.float32)
        cost = jnp.sum((cx[:, None, :] - cy[None, :, :]) ** 2, axis=-1)
        probe = jnp.asarray(rng.standard_normal((40, 30)), dtype=jnp.float32)

        for thresh in (1e-6, 0.0):
            plan_u, err_u, conv_u, status_u = sinkhorn_plan(
                cost,
                regularization=0.1,
                max_iter=5,
                threshold=thresh,
            )
            assert bool(jnp.all(jnp.isfinite(plan_u)))
            assert not bool(conv_u)
            assert int(status_u) == int(Status.MAX_ITERS)
            assert float(err_u) > 0.5
            grad_u = jax.grad(
                lambda cc, _t=thresh: jnp.sum(
                    sinkhorn_plan(cc, regularization=0.1, max_iter=5, threshold=_t).plan * probe
                )
            )(cost)
            assert bool(jnp.all(jnp.isnan(grad_u)))
            _, jvp_u = jax.jvp(
                lambda cc, _t=thresh: (
                    sinkhorn_plan(cc, regularization=0.1, max_iter=5, threshold=_t).plan
                ),
                (cost,),
                (jnp.ones_like(cost),),
            )
            assert bool(jnp.all(jnp.isnan(jvp_u)))

        # Under batched 3D vmap, a converged slice keeps finite gradients while an unconverged slice is NaN.
        batched_cost = jnp.stack([cost, cost * 1.0e4], axis=0)
        batched_res = sinkhorn_plan(batched_cost, regularization=0.1)
        assert bool(batched_res.converged[0])
        assert not bool(batched_res.converged[1])
        batched_grads = jax.grad(
            lambda bc: jnp.sum(sinkhorn_plan(bc, regularization=0.1).plan * probe[None, :, :])
        )(batched_cost)
        assert bool(jnp.all(jnp.isfinite(batched_grads[0])))
        assert bool(jnp.all(jnp.isnan(batched_grads[1])))

    def test_float32_gradient_is_invariant_to_loss_scale_and_unequal_masses_converge(self) -> None:
        """Relative CG tolerance eliminates loss-scale dependence; rescaled duals converge for unequal masses."""
        rng = np.random.default_rng(2026)
        cx_np = rng.standard_normal((40, 3))
        cy_np = rng.standard_normal((30, 3)) + 0.5
        probe_np = rng.standard_normal((40, 30))
        cost = jnp.sum(
            (
                jnp.asarray(cx_np, dtype=jnp.float32)[:, None, :]
                - jnp.asarray(cy_np, dtype=jnp.float32)[None, :, :]
            )
            ** 2,
            axis=-1,
        )
        probe = jnp.asarray(probe_np, dtype=jnp.float32)

        with jax.enable_x64(True):
            c64 = jnp.sum(
                (
                    jnp.asarray(cx_np, dtype=jnp.float64)[:, None, :]
                    - jnp.asarray(cy_np, dtype=jnp.float64)[None, :, :]
                )
                ** 2,
                axis=-1,
            )
            w64 = jnp.asarray(probe_np, dtype=jnp.float64)
            k_grad = mixed_condition_number(
                jax.grad(
                    lambda cc: jnp.sum(
                        sinkhorn_plan(cc, regularization=0.1, threshold=1e-13).plan * w64
                    )
                ),
                c64,
            )

        grad_unit = jax.grad(
            lambda cc: jnp.sum(sinkhorn_plan(cc, regularization=0.1).plan * probe)
        )(cost)
        chex.assert_tree_all_finite(grad_unit)
        for scale_val in (1e-2, 1e-4, 1e-6):
            scale = jnp.float32(scale_val)
            grad_scaled = (
                jax.grad(
                    lambda cc, _s=scale: (
                        _s * jnp.sum(sinkhorn_plan(cc, regularization=0.1).plan * probe)
                    )
                )(cost)
                / scale
            )
            chex.assert_tree_all_finite(grad_scaled)
            assert_forward_error(
                grad_scaled,
                grad_unit,
                condition=1.0,
                what=f"float32 Sinkhorn loss-scale invariance at s={scale_val}",
            )

        batch_4 = jnp.stack([cost, cost * 0.9, cost * 1.1, cost * 0.8], axis=0)
        grad_mean = jax.grad(
            lambda bc: jnp.mean(
                jnp.sum(sinkhorn_plan(bc, regularization=0.1).plan * probe, axis=(1, 2))
            )
        )(batch_4)[0]
        chex.assert_tree_all_finite(grad_mean)
        assert_forward_error(
            4.0 * grad_mean,
            grad_unit,
            condition=k_grad,
            what="float32 Sinkhorn mean-over-batch gradient invariance",
        )

        # Unequal positive total masses (sum(a) = 4, sum(b) = 1) converge to Status.SUCCESS.
        a_un = jnp.full((40,), 4.0 / 40.0, dtype=jnp.float32)
        b_un = jnp.full((30,), 1.0 / 30.0, dtype=jnp.float32)
        plan_un, err_un, conv_un, status_un = sinkhorn_plan(cost, a_un, b_un, regularization=0.1)
        assert bool(conv_un)
        assert int(status_un) == int(Status.SUCCESS)
        assert float(err_un) <= _default_sinkhorn_threshold(40, 30, jnp.dtype(jnp.float32))
        chex.assert_tree_all_finite(plan_un)
        assert_forward_error(
            jnp.sum(plan_un, axis=0),
            b_un,
            condition=max(1.0, float(jnp.max(cost)) / 0.1),
            what="unequal-mass column marginal",
        )
        # At threshold=0.0 (unattainable below the float32 rounding floor), exact fixed-point
        # stationarity reports unsuccessful Status.STALLED and refuses tangents with NaN.
        res_un_floor = sinkhorn_plan(cost, a_un, b_un, regularization=0.1, threshold=0.0)
        assert not bool(res_un_floor.converged)
        assert int(res_un_floor.status) == int(Status.STALLED)
        assert float(res_un_floor.marginal_error) <= 2.0e-6
        g_un_floor = jax.grad(
            lambda cc: jnp.sum(
                sinkhorn_plan(cc, a_un, b_un, regularization=0.1, threshold=0.0).plan * probe
            )
        )(cost)
        assert bool(jnp.all(jnp.isnan(g_un_floor)))
        g_un = jax.grad(
            lambda cc, mu, nu: jnp.sum(sinkhorn_plan(cc, mu, nu, regularization=0.1).plan * probe),
            argnums=(0, 1, 2),
        )(cost, a_un, b_un)
        chex.assert_tree_all_finite(g_un)

    def test_traced_and_relative_regularization_gradients(self) -> None:
        """Traced and relative regularization compose under jit and differentiate accurately."""
        with jax.enable_x64(True):
            rng = np.random.default_rng(77)
            c64 = jnp.asarray(rng.uniform(0.1, 1.4, (5, 6)), dtype=jnp.float64)
            a64 = jnp.array([0.4, 0.6, 0.0, 0.5, 0.5], dtype=jnp.float64)
            b64 = jnp.array([0.2, 0.0, 0.3, 0.1, 0.25, 0.15], dtype=jnp.float64)
            w64 = jnp.asarray(rng.standard_normal((5, 6)), dtype=jnp.float64)
            eps64 = jnp.asarray(0.12, dtype=jnp.float64)

            def unrolled_eps(
                eps_val: jax.Array, cost_in: jax.Array, weights_in: jax.Array
            ) -> jax.Array:
                act_a = a64 > 0
                act_b = b64 > 0
                ta = jnp.where(act_a, (jnp.sum(b64) / jnp.sum(a64)) * a64, 0.0)
                log_a = jnp.where(act_a, jnp.log(jnp.where(act_a, ta, 1.0)), 0.0)
                log_b = jnp.where(act_b, jnp.log(jnp.where(act_b, b64, 1.0)), 0.0)

                def step(g_prev: jax.Array, _i: jax.Array) -> tuple[jax.Array, None]:
                    tf = jnp.where(
                        act_b[None, :],
                        log_b[None, :] + (g_prev[None, :] - cost_in) / eps_val,
                        -jnp.inf,
                    )
                    f_next = jnp.where(act_a, -eps_val * jax.nn.logsumexp(tf, axis=1), 0.0)
                    tg = jnp.where(
                        act_a[:, None],
                        log_a[:, None] + (f_next[:, None] - cost_in) / eps_val,
                        -jnp.inf,
                    )
                    g_next = jnp.where(act_b, -eps_val * jax.nn.logsumexp(tg, axis=0), 0.0)
                    return g_next, None

                g_end, _ = jax.lax.scan(step, jnp.zeros_like(b64), jnp.arange(900))
                tf_end = jnp.where(
                    act_b[None, :], log_b[None, :] + (g_end[None, :] - cost_in) / eps_val, -jnp.inf
                )
                f_end = jnp.where(act_a, -eps_val * jax.nn.logsumexp(tf_end, axis=1), 0.0)
                act = act_a[:, None] & act_b[None, :]
                lp = jnp.where(
                    act,
                    log_a[:, None]
                    + log_b[None, :]
                    + (f_end[:, None] + g_end[None, :] - cost_in) / eps_val,
                    0.0,
                )
                return jnp.sum(jnp.where(act, jnp.exp(lp), 0.0) * weights_in)

            traced_res = jax.jit(lambda cc, ee: sinkhorn_plan(cc, a64, b64, regularization=ee))(
                c64, eps64
            )
            assert bool(traced_res.converged)
            g_eps_got = jax.jit(
                jax.grad(
                    lambda ee: jnp.sum(
                        sinkhorn_plan(c64, a64, b64, regularization=ee, threshold=1e-14).plan * w64
                    )
                )
            )(eps64)
            g_eps_ref = jax.grad(lambda ee: unrolled_eps(ee, c64, w64))(eps64)
            k_geps = mixed_condition_number(
                lambda ee, cc, ww: jax.grad(lambda e_: unrolled_eps(e_, cc, ww))(ee),
                eps64,
                c64,
                w64,
            )
            chex.assert_tree_all_finite((g_eps_got, g_eps_ref))
            assert_forward_error(
                g_eps_got,
                g_eps_ref,
                condition=k_geps,
                what="implicit Sinkhorn gradient wrt regularization",
            )

            rel_default = sinkhorn_plan(c64, a64, b64, regularization=None, threshold=1e-14)
            rel_scaled = sinkhorn_plan(
                100.0 * c64,
                a64,
                b64,
                regularization=0.05,
                relative_regularization=True,
                threshold=1e-14,
            )
            chex.assert_tree_all_finite((rel_default.plan, rel_scaled.plan))
            assert_forward_error(
                rel_scaled.plan,
                rel_default.plan,
                condition=1.0,
                what="relative regularization cost-scale invariance",
            )
            const_c = jnp.full((4, 5), 3.0, dtype=jnp.float64)
            const_res, const_grad = jax.value_and_grad(
                lambda cc: jnp.sum(
                    sinkhorn_plan(cc, regularization=None).plan * jnp.arange(20).reshape(4, 5)
                )
            )(const_c)
            chex.assert_tree_all_finite((const_res, const_grad))

    def test_ill_conditioned_near_duplicate_schur_cg_accuracy(self) -> None:
        """300x300 near-duplicate Schur solve converges past 256 iterations with Jacobi preconditioning."""
        with jax.enable_x64(True):
            rng_nd = np.random.default_rng(2626)
            bx = rng_nd.standard_normal((150, 3))
            cx_nd = np.concatenate([bx, bx + 1e-3 * rng_nd.standard_normal(bx.shape)], axis=0)
            by = rng_nd.standard_normal((150, 3)) + 0.2
            cy_nd = np.concatenate([by, by + 1e-3 * rng_nd.standard_normal(by.shape)], axis=0)
            c_nd = np.sum((cx_nd[:, None, :] - cy_nd[None, :, :]) ** 2, axis=-1)
            w_nd = rng_nd.standard_normal((300, 300))

            c_nd64 = jnp.asarray(c_nd, dtype=jnp.float64)
            w_nd64 = jnp.asarray(w_nd, dtype=jnp.float64)
            res_nd64 = sinkhorn_plan(c_nd64, regularization=0.01, max_iter=50_000, threshold=1e-5)
            assert bool(res_nd64.converged)
            p_np = np.asarray(res_nd64.plan)
            kkt_nd = np.block(
                [
                    [np.diag(p_np.sum(axis=1)), p_np],
                    [p_np.T, np.diag(p_np.sum(axis=0))],
                ]
            )
            pw_nd = p_np * w_nd
            uv_nd, *_ = np.linalg.lstsq(
                kkt_nd, np.concatenate([pw_nd.sum(axis=1), pw_nd.sum(axis=0)]), rcond=None
            )
            g_nd_ref = (p_np / 0.01) * (uv_nd[:300, None] + uv_nd[300:][None, :] - w_nd)
            g_nd64 = jax.grad(
                lambda cc: jnp.sum(
                    sinkhorn_plan(cc, regularization=0.01, max_iter=50_000, threshold=1e-5).plan
                    * w_nd64
                )
            )(c_nd64)
            chex.assert_tree_all_finite(g_nd64)
            assert_forward_error(
                g_nd64,
                g_nd_ref,
                condition=float(np.max(c_nd)) / 0.01,
                what="300x300 near-duplicate float64 Schur CG gradient",
            )

    def test_invalid_arguments_raise_or_poison_under_jit(self) -> None:
        c2 = jnp.ones((3, 4), dtype=jnp.float32)
        with pytest.raises(ValueError, match="regularization must be finite and positive"):
            sinkhorn_plan(c2, regularization=0.0)
        with pytest.raises(TypeError, match="regularization must be a numeric scalar"):
            sinkhorn_plan(c2, regularization=True)
        with pytest.raises(ValueError, match="max_iter must be finite and positive"):
            sinkhorn_plan(c2, max_iter=0)
        with pytest.raises(ValueError, match="threshold must be finite and non-negative"):
            sinkhorn_plan(c2, threshold=-1e-6)
        with pytest.raises(ValueError, match="cost must be 2D"):
            sinkhorn_plan(jnp.ones((4,), dtype=jnp.float32))
        with pytest.raises(ValueError, match="non-empty"):
            sinkhorn_plan(jnp.zeros((0, 3), dtype=jnp.float32))
        with pytest.raises(ValueError, match="non-empty"):
            sinkhorn_plan(jnp.zeros((2, 0, 3), dtype=jnp.float32))
        with pytest.raises(ValueError, match="marginal a"):
            sinkhorn_plan(c2, a=jnp.ones((5,), dtype=jnp.float32))
        with pytest.raises(ValueError, match="marginal b"):
            sinkhorn_plan(c2, b=jnp.ones((5,), dtype=jnp.float32))
        with pytest.raises(ValueError, match="marginal a must be non-negative"):
            sinkhorn_plan(c2, a=jnp.array([0.5, 0.6, -0.1], dtype=jnp.float32))
        with pytest.raises(ValueError, match="marginal b must be finite"):
            sinkhorn_plan(c2, b=jnp.array([0.25, 0.25, 0.25, jnp.nan], dtype=jnp.float32))
        with pytest.raises(ValueError, match="marginal a"):
            sinkhorn_plan(jnp.ones((2, 3, 4), dtype=jnp.float32), a=jnp.ones((5, 3)))
        with pytest.raises(ValueError, match="marginal b"):
            sinkhorn_plan(jnp.ones((2, 3, 4), dtype=jnp.float32), b=jnp.ones((5, 4)))

        # Under jax.jit, negative marginals or non-positive regularization refuse silently dropping mass.
        bad_a = jnp.array([0.5, 0.6, -0.1], dtype=jnp.float32)
        res_neg = jax.jit(lambda mu: sinkhorn_plan(c2, a=mu))(bad_a)
        assert not bool(res_neg.converged)
        assert int(res_neg.status) == int(Status.NONFINITE)
        assert bool(jnp.all(jnp.isnan(res_neg.plan)))
        assert bool(jnp.isnan(res_neg.marginal_error))
        g_neg = jax.jit(jax.grad(lambda cc, mu: jnp.sum(sinkhorn_plan(cc, a=mu).plan)))(c2, bad_a)
        assert bool(jnp.all(jnp.isnan(g_neg)))

    def test_seeded_float32_defaults_eager_and_jit_against_float64(self) -> None:
        """Default float32 Sinkhorn agrees in status per seed across eager and jit on 80 seeds."""
        thresh_12_9 = _default_sinkhorn_threshold(12, 9, jnp.dtype(jnp.float32))
        assert _default_sinkhorn_threshold(12, 9, jnp.dtype(jnp.float64)) == 1.0e-6
        jit_plan = jax.jit(sinkhorn_plan)
        jit_grad = jax.jit(jax.grad(lambda cc, ww: jnp.sum(sinkhorn_plan(cc).plan * ww)))
        jit_jacfwd = jax.jit(jax.jacfwd(lambda cc: sinkhorn_plan(cc).plan))
        n_ok_main = 0
        n_ok_alt = 0

        for base_seed in (10_000, 0):
            for seed in range(40):
                rng = np.random.default_rng(base_seed + seed)
                pts_x = rng.standard_normal((12, 3))
                pts_y = rng.standard_normal((9, 3)) + 0.35
                probe_np = rng.standard_normal((12, 9))
                cost_np = np.sum((pts_x[:, None, :] - pts_y[None, :, :]) ** 2, axis=-1)
                cond = max(1.0, float(np.max(cost_np)) / 0.1)

                c32 = jnp.asarray(cost_np, dtype=jnp.float32)
                w32 = jnp.asarray(probe_np, dtype=jnp.float32)
                res_eager = sinkhorn_plan(c32)
                res_jit = jit_plan(c32)
                assert int(res_eager.status) == int(res_jit.status), (
                    f"seed={base_seed + seed}: eager status={int(res_eager.status)} "
                    f"(err={float(res_eager.marginal_error):.3e}) != "
                    f"jit status={int(res_jit.status)} (err={float(res_jit.marginal_error):.3e})"
                )
                assert bool(res_eager.converged) == bool(res_jit.converged)

                with jax.enable_x64(True):
                    res64 = sinkhorn_plan(jnp.asarray(cost_np, dtype=jnp.float64))

                g_eager = jax.grad(lambda cc, w=w32: jnp.sum(sinkhorn_plan(cc).plan * w))(c32)
                g_jit = jit_grad(c32, w32)
                jf_jit = jit_jacfwd(c32)
                if bool(res_eager.converged):
                    if base_seed == 10_000:
                        n_ok_main += 1
                    else:
                        n_ok_alt += 1
                    assert int(res_eager.status) == int(Status.SUCCESS)
                    assert float(res_eager.marginal_error) <= thresh_12_9
                    assert float(res_jit.marginal_error) <= thresh_12_9
                    _, jvp_jit = jax.jit(
                        lambda cc, w=w32: jax.jvp(lambda z: sinkhorn_plan(z).plan, (cc,), (w,))
                    )(c32)
                    chex.assert_tree_all_finite(
                        (res_eager.plan, g_eager, res_jit.plan, g_jit, jf_jit, jvp_jit)
                    )
                    assert_forward_error(
                        res_eager.plan,
                        res64.plan,
                        condition=cond,
                        what=f"seeded 12x9 float32 eager plan (seed={base_seed + seed})",
                    )
                    assert_forward_error(
                        res_jit.plan,
                        res64.plan,
                        condition=cond,
                        what=f"seeded 12x9 float32 jit plan (seed={base_seed + seed})",
                    )
                else:
                    assert int(res_eager.status) in (int(Status.STALLED), int(Status.MAX_ITERS))
                    assert bool(jnp.all(jnp.isnan(g_eager)))
                    assert bool(jnp.all(jnp.isnan(g_jit)))
                    assert bool(jnp.all(jnp.isnan(jf_jit)))

        assert n_ok_main >= 30
        assert n_ok_alt >= 30

    def test_seeded_float32_batched_jacfwd_and_tiny_jvp_finiteness(self) -> None:
        """pow2_divisor CG RHS rescaling keeps batched jacfwd and 1e-17 vmap(jvp) finite across 40 seeds."""
        mu12 = jnp.full((12,), 1.0 / 12.0, dtype=jnp.float32)
        nu9 = jnp.full((9,), 1.0 / 9.0, dtype=jnp.float32)
        jit_core_jacfwd = jax.jit(
            jax.jacfwd(
                lambda cc: cast(
                    tuple[jax.Array, jax.Array, jax.Array],
                    _sinkhorn_plan_implicit_core(cc, mu12, nu9, jnp.float32(0.1), 10_000, 1e-6),
                )[0]
            )
        )
        for seed in range(40):
            rng = np.random.default_rng(10_000 + seed)
            pts_x = rng.standard_normal((12, 3))
            pts_y = rng.standard_normal((9, 3)) + 0.35
            c32 = jnp.asarray(
                np.sum((pts_x[:, None, :] - pts_y[None, :, :]) ** 2, axis=-1),
                dtype=jnp.float32,
            )
            chex.assert_tree_all_finite(jit_core_jacfwd(c32))

        rng0 = np.random.default_rng(10_000)
        c0 = jnp.asarray(
            np.sum(
                (
                    rng0.standard_normal((12, 3))[:, None, :]
                    - rng0.standard_normal((9, 3))[None, :, :]
                )
                ** 2,
                axis=-1,
            ),
            dtype=jnp.float32,
        )
        tangents_2 = jnp.stack(
            [jnp.ones_like(c0), jnp.zeros_like(c0).at[0, 0].set(jnp.float32(1e-17))],
            axis=0,
        )
        batched_jvps = jax.jit(
            jax.vmap(lambda dc: jax.jvp(lambda z: sinkhorn_plan(z).plan, (c0,), (dc,))[1])
        )(tangents_2)
        chex.assert_tree_all_finite(batched_jvps)

    def test_relative_regularization_detaches_std_cost_gradient_and_refuses_stalled_floor(
        self,
    ) -> None:
        """Relative regularization=None detaches std(cost); sub-floor float32 threshold refuses."""
        rng40 = np.random.default_rng(2026)
        cx40 = rng40.standard_normal((40, 3))
        cy40 = rng40.standard_normal((30, 3)) + 0.5
        w40 = jnp.asarray(rng40.standard_normal((40, 30)), dtype=jnp.float32)
        c40_np = np.sum((cx40[:, None, :] - cy40[None, :, :]) ** 2, axis=-1)
        c40_32 = jnp.asarray(c40_np, dtype=jnp.float32)
        res_stall_e = sinkhorn_plan(c40_32, regularization=None, threshold=1e-8)
        res_stall_j = jax.jit(lambda cc: sinkhorn_plan(cc, regularization=None, threshold=1e-8))(
            c40_32
        )
        refusal_statuses = {int(Status.STALLED), int(Status.MAX_ITERS)}
        assert not bool(res_stall_e.converged)
        assert not bool(res_stall_j.converged)
        assert int(res_stall_e.status) in refusal_statuses
        assert int(res_stall_j.status) in refusal_statuses
        g_stall = jax.grad(
            lambda cc: jnp.sum(sinkhorn_plan(cc, regularization=None, threshold=1e-8).plan * w40)
        )(c40_32)
        assert bool(jnp.all(jnp.isnan(g_stall)))

        # Documented remedies: default threshold=None in float32 or float64 at threshold=1e-8.
        with jax.enable_x64(True):
            c40_64 = jnp.asarray(c40_np, dtype=jnp.float64)
            res64_tight = sinkhorn_plan(c40_64, regularization=None, threshold=1e-8)
            assert bool(res64_tight.converged)
            assert int(res64_tight.status) == int(Status.SUCCESS)

        res_rel = sinkhorn_plan(c40_32, regularization=None)
        assert bool(res_rel.converged)
        assert int(res_rel.status) == int(Status.SUCCESS)
        g_rel = jax.grad(lambda cc: jnp.sum(sinkhorn_plan(cc, regularization=None).plan * w40))(
            c40_32
        )
        fixed_eps32 = jnp.float32(0.05) * jnp.std(c40_32)
        g_fixed = jax.grad(
            lambda cc: jnp.sum(sinkhorn_plan(cc, regularization=fixed_eps32).plan * w40)
        )(c40_32)
        chex.assert_tree_all_finite((res_rel.plan, g_rel, g_fixed))
        assert_forward_error(
            g_rel,
            g_fixed,
            condition=1.0,
            what="detached relative regularization gradient matches fixed std(cost) scale",
        )

    def test_mass_scaled_marginals_and_zero_mass_infinite_cost_padding(self) -> None:
        """Threshold scales with total mass; zero-mass +inf costs produce zero coupling without NaN."""
        rng = np.random.default_rng(9101)
        pts_x = rng.standard_normal((12, 3))
        pts_y = rng.standard_normal((9, 3)) + 0.2
        c32 = jnp.asarray(
            np.sum((pts_x[:, None, :] - pts_y[None, :, :]) ** 2, axis=-1), dtype=jnp.float32
        )
        a_1000 = jnp.full((12,), 1000.0 / 12.0, dtype=jnp.float32)
        b_1000 = jnp.full((9,), 1000.0 / 9.0, dtype=jnp.float32)
        res_1000 = sinkhorn_plan(c32, a_1000, b_1000)
        assert bool(res_1000.converged)
        assert int(res_1000.status) == int(Status.SUCCESS)
        assert float(res_1000.marginal_error) <= 1000.0 * _default_sinkhorn_threshold(
            12, 9, jnp.dtype(jnp.float32)
        )
        assert_forward_error(
            jnp.sum(res_1000.plan, axis=0),
            b_1000,
            condition=max(1.0, float(jnp.max(c32)) / 0.1),
            what="1000x mass-scaled column marginal",
        )
        g_1000 = jax.grad(lambda cc: jnp.sum(sinkhorn_plan(cc, a_1000, b_1000).plan * cc))(c32)
        chex.assert_tree_all_finite((res_1000.plan, g_1000))

        cost_inf = jnp.array(
            [
                [jnp.inf, jnp.inf, jnp.inf],
                [jnp.inf, 0.2, 0.9],
                [jnp.inf, 0.8, 0.1],
            ],
            dtype=jnp.float32,
        )
        a_pad = jnp.array([0.0, 0.4, 0.6], dtype=jnp.float32)
        b_pad = jnp.array([0.0, 0.5, 0.5], dtype=jnp.float32)
        probe_pad = jnp.ones((3, 3), dtype=jnp.float32)
        for reg_arg in (0.1, None):
            res_inf = sinkhorn_plan(cost_inf, a_pad, b_pad, regularization=reg_arg)
            assert bool(res_inf.converged)
            assert int(res_inf.status) == int(Status.SUCCESS)
            chex.assert_tree_all_finite(res_inf.plan)
            np.testing.assert_array_equal(
                np.asarray(res_inf.plan[0, :]), np.zeros(3, dtype=np.float32)
            )
            np.testing.assert_array_equal(
                np.asarray(res_inf.plan[:, 0]), np.zeros(3, dtype=np.float32)
            )
            g_inf = jax.grad(
                lambda cc, mu, nu, _r=reg_arg: jnp.sum(
                    sinkhorn_plan(cc, mu, nu, regularization=_r).plan * probe_pad
                ),
                argnums=(0, 1, 2),
            )(cost_inf, a_pad, b_pad)
            chex.assert_tree_all_finite(g_inf)

    def test_cost_scale_covariance_column_offsets_and_heavy_tailed_costs(self) -> None:
        """Joint (cost, regularization) scaling, column offsets, and heavy-tailed costs."""
        for s in range(10):
            rng_s = np.random.default_rng(500 + s)
            px = rng_s.standard_normal((12, 3))
            py = rng_s.standard_normal((9, 3)) + 0.35
            c_np = np.sum((px[:, None, :] - py[None, :, :]) ** 2, axis=-1)
            with jax.enable_x64(True):
                ref64 = sinkhorn_plan(
                    jnp.asarray(c_np, dtype=jnp.float64),
                    regularization=0.1,
                    threshold=1e-13,
                )
            r_unscaled = sinkhorn_plan(jnp.asarray(c_np, dtype=jnp.float32), regularization=0.1)
            r_scaled = sinkhorn_plan(
                jnp.asarray(1e-4 * c_np, dtype=jnp.float32), regularization=1e-5
            )
            if bool(r_scaled.converged):
                assert int(r_scaled.status) == int(Status.SUCCESS)
                assert float(r_scaled.marginal_error) <= _default_sinkhorn_threshold(
                    12, 9, jnp.dtype(jnp.float32)
                )
                cond_s = max(1.0, float(np.max(c_np)) / 0.1)
                assert_forward_error(
                    r_scaled.plan,
                    ref64.plan,
                    condition=cond_s,
                    what=f"1e-4 scaled-cost Sinkhorn coupling (seed={s})",
                )
                assert_forward_error(
                    r_scaled.plan,
                    r_unscaled.plan,
                    condition=cond_s,
                    what=f"scaled vs unscaled float32 Sinkhorn coupling (seed={s})",
                )

        rng_col = np.random.default_rng(707)
        base_np = rng_col.uniform(0.1, 2.0, size=(12, 9))
        col_offset_np = rng_col.uniform(5.0e3, 1.0e4, size=(1, 9))
        with jax.enable_x64(True):
            ref_col64 = sinkhorn_plan(
                jnp.asarray(base_np, dtype=jnp.float64), regularization=0.1, threshold=1e-13
            ).plan
            k_col = mixed_condition_number(
                lambda cc: sinkhorn_plan(cc, regularization=0.1, threshold=1e-12).plan,
                jnp.asarray(base_np + col_offset_np, dtype=jnp.float64),
            )
        res_col32 = sinkhorn_plan(
            jnp.asarray(base_np + col_offset_np, dtype=jnp.float32), regularization=0.1
        )
        assert bool(res_col32.converged)
        assert int(res_col32.status) == int(Status.SUCCESS)
        assert_forward_error(
            res_col32.plan,
            ref_col64,
            condition=k_col,
            what="float32 Sinkhorn coupling under 1e4 column offsets",
        )

        for s_ht in range(6):
            rng_ht = np.random.default_rng(900 + s_ht)
            c_ht = jnp.asarray(np.exp(1.8 * rng_ht.standard_normal((12, 9))), dtype=jnp.float32)
            res_ht = sinkhorn_plan(c_ht, regularization=0.5)
            if bool(res_ht.converged):
                assert int(res_ht.status) == int(Status.SUCCESS)
                assert float(res_ht.marginal_error) <= _default_sinkhorn_threshold(
                    12, 9, jnp.dtype(jnp.float32)
                )
            else:
                assert int(res_ht.status) in (int(Status.STALLED), int(Status.MAX_ITERS))

    def test_vmap_per_lane_statuses_and_double_where_shared_parameter_masking(self) -> None:
        """Per-lane vmap statuses (SUCCESS, MAX_ITERS) and input-side double-where masking."""
        base_np = np.random.default_rng(707).uniform(0.1, 2.0, size=(12, 9))
        c_easy = jnp.asarray(base_np, dtype=jnp.float32)
        c_hard = jnp.asarray(base_np * 1.0e4, dtype=jnp.float32)
        batch_costs = jnp.stack([c_easy, c_hard], axis=0)
        batch_eps = jnp.array([0.5, 0.1], dtype=jnp.float32)
        vmap_res = jax.jit(
            jax.vmap(lambda cc, ee: sinkhorn_plan(cc, regularization=ee, max_iter=400))
        )(batch_costs, batch_eps)
        assert int(vmap_res.status[0]) == int(Status.SUCCESS)
        assert int(vmap_res.status[1]) == int(Status.MAX_ITERS)
        np.testing.assert_array_equal(np.asarray(vmap_res.converged), np.array([True, False]))

        probe_b = c_easy
        ok_mask = vmap_res.converged

        def output_only_loss(theta: jax.Array) -> jax.Array:
            def lane(cc: jax.Array, ee: jax.Array, ok: jax.Array) -> jax.Array:
                p = sinkhorn_plan(theta * cc, regularization=ee, max_iter=400).plan
                return jnp.where(ok, jnp.sum(p * probe_b), 0.0)

            return jnp.sum(jax.vmap(lane)(batch_costs, batch_eps, ok_mask))

        def double_where_loss(theta: jax.Array) -> jax.Array:
            def lane(cc: jax.Array, ee: jax.Array, ok: jax.Array) -> jax.Array:
                t_lane = jnp.where(ok, theta, jax.lax.stop_gradient(theta))
                p = sinkhorn_plan(t_lane * cc, regularization=ee, max_iter=400).plan
                return jnp.where(ok, jnp.sum(p * probe_b), 0.0)

            return jnp.sum(jax.vmap(lane)(batch_costs, batch_eps, ok_mask))

        theta0 = jnp.float32(1.0)
        assert bool(jnp.isnan(jax.grad(output_only_loss)(theta0)))
        g_dw = jax.jit(jax.grad(double_where_loss))(theta0)
        g_lane0 = jax.grad(
            lambda t: jnp.sum(
                sinkhorn_plan(t * c_easy, regularization=0.5, max_iter=400).plan * probe_b
            )
        )(theta0)
        chex.assert_tree_all_finite((g_dw, g_lane0))
        assert_forward_error(
            g_dw, g_lane0, condition=1.0, what="input-side double-where shared-parameter batch loss"
        )


class TestSlicedWasserstein:
    """``SW_p = (E_theta[W_p^p(theta)])^(1/p)`` over random unit directions (Bonneel et al. 2015)."""

    def test_identical_samples(self) -> None:
        x = jnp.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        assert sliced_wasserstein(x, x, key=jax.random.key(0)) == pytest.approx(0.0, abs=1e-6)

    def test_one_dimension_is_the_exact_wasserstein_distance(self) -> None:
        x = jnp.array([0.0, 1.0, 2.0, 5.0])
        y = jnp.array([1.0, 3.0, 4.0, 6.0])
        # Sorted differences 1, 2, 2, 1: W_2 = sqrt(mean([1, 4, 4, 1])) = sqrt(2.5).
        result = sliced_wasserstein(x, y, key=jax.random.key(0), num_projections=8)
        assert float(result) == pytest.approx(np.sqrt(2.5), rel=1e-5)

    @pytest.mark.parametrize("dimension", [2, 10])
    def test_a_shift_gives_its_norm_over_root_dimension(self, dimension: int) -> None:
        """For y = x + v every direction's W_2 is |<v, theta>|, and E[<v, theta>^2] = |v|^2 / d.

        The mean of per-direction W_2, which is not SW_2, converges elsewhere: |v| E|theta_1|
        (2 / pi for d = 2, about 0.25 for d = 10 against 0.316).
        """
        x = jax.random.normal(jax.random.key(1), (64, dimension))
        v = jnp.arange(1.0, dimension + 1.0)
        result = sliced_wasserstein(x, x + v, key=jax.random.key(2), num_projections=20_000)
        expected = float(jnp.linalg.norm(v)) / np.sqrt(dimension)
        assert float(result) == pytest.approx(expected, rel=0.02)

    def test_order_one_is_the_mean_of_per_direction_distances(self) -> None:
        x = jnp.array([[0.0, 0.0], [1.0, 0.0]])
        y = x + jnp.array([3.0, 4.0])
        # W_1 along theta is |<(3, 4), theta>|; E|<v, theta>| = |v| * 2 / pi in two dimensions.
        result = sliced_wasserstein(x, y, p=1.0, key=jax.random.key(3), num_projections=20_000)
        assert float(result) == pytest.approx(5.0 * 2.0 / np.pi, rel=0.02)

    def test_symmetric(self) -> None:
        x = jnp.array([[0.0, 0.0], [1.0, 1.0]])
        y = jnp.array([[2.0, 2.0], [3.0, 3.0]])
        key = jax.random.key(0)
        assert float(sliced_wasserstein(x, y, key=key)) == pytest.approx(
            float(sliced_wasserstein(y, x, key=key)), rel=1e-6
        )

    def test_a_key_is_required(self) -> None:
        x = jnp.array([[0.0], [1.0]])
        with pytest.raises(TypeError, match="key"):
            sliced_wasserstein(x, x, key=None)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            sliced_wasserstein(x, x)  # type: ignore[call-arg]

    def test_rngs_is_refused_in_favor_of_explicit_key(self) -> None:
        x = jnp.array([[0.0, 0.0], [1.0, 0.0]])
        y = x + 1.0
        with pytest.raises(TypeError, match="key"):
            sliced_wasserstein(x, y, key=nnx.Rngs(sample=7))  # type: ignore[arg-type]

    def test_the_default_projection_count(self) -> None:
        assert inspect.signature(sliced_wasserstein).parameters["num_projections"].default == 256

    def test_unequal_sample_counts_are_refused(self) -> None:
        with pytest.raises(ValueError, match="same number of samples"):
            sliced_wasserstein(jnp.zeros((3, 2)), jnp.zeros((4, 2)), key=jax.random.key(0))

    def test_jit_traces_once_for_new_keys_and_data(self) -> None:
        counter = TraceCounter()
        compiled = jax.jit(counter.wrap(sliced_wasserstein), static_argnames=("num_projections",))
        x = jnp.ones((5, 3))
        with counter.expect(new_traces=1):
            compiled(x, x + 1.0, key=jax.random.key(0), num_projections=16)
        with counter.expect(new_traces=0):
            compiled(x * 2.0, x, key=jax.random.key(1), num_projections=16)

    def test_vmap_over_keys_matches_separate_calls(self) -> None:
        x = jax.random.normal(jax.random.key(4), (8, 3))
        y = x + 0.5
        keys = jax.random.split(jax.random.key(5), 3)
        batched = jax.vmap(lambda k: sliced_wasserstein(x, y, key=k, num_projections=32))(keys)
        separate = jnp.stack([sliced_wasserstein(x, y, key=k, num_projections=32) for k in keys])
        np.testing.assert_allclose(np.asarray(batched), np.asarray(separate), rtol=1e-5, atol=1e-6)

    def test_gradient_is_finite_including_at_identical_samples(self) -> None:
        x = jax.random.normal(jax.random.key(6), (6, 2))
        key = jax.random.key(7)
        at_zero = jax.grad(lambda z: sliced_wasserstein(z, x, key=key))(x)
        apart = jax.grad(lambda z: sliced_wasserstein(z, x + 1.0, key=key))(x)
        assert bool(jnp.all(jnp.isfinite(at_zero)))
        assert bool(jnp.all(jnp.isfinite(apart)))
        assert float(jnp.abs(apart).sum()) > 0.0

    def test_returns_jax_scalar(self) -> None:
        x = jnp.array([[0.0], [1.0]])
        result = sliced_wasserstein(x, x, key=jax.random.key(0))
        assert isinstance(result, jax.Array)
        assert result.shape == ()


class TestBregmanDivergence:
    """Tests for bregman_divergence."""

    def test_squared_euclidean(self) -> None:
        # psi = 0.5 * ||x||^2 → D = 0.5 * ||x - y||^2
        x = jnp.array([1.0, 0.0])
        y = jnp.array([0.0, 1.0])

        def psi(z: jax.Array) -> jax.Array:
            return 0.5 * jnp.sum(z**2)

        result = bregman_divergence(x, y, generator=psi)
        expected = 0.5 * jnp.sum((x - y) ** 2)
        assert result == pytest.approx(float(expected), abs=1e-4)

    def test_auto_grad(self) -> None:
        # generator_grad=None → uses jax.grad
        x = jnp.array([2.0, 1.0])
        y = jnp.array([1.0, 2.0])

        def psi(z: jax.Array) -> jax.Array:
            return 0.5 * jnp.sum(z**2)

        result = bregman_divergence(x, y, generator=psi)
        assert isinstance(result, jax.Array)
        assert result >= -1e-6

    def test_non_negative(self) -> None:
        x = jnp.array([0.3, 0.7])
        y = jnp.array([0.6, 0.4])

        def psi(z: jax.Array) -> jax.Array:
            return 0.5 * jnp.sum(z**2)

        result = bregman_divergence(x, y, generator=psi)
        assert result >= -1e-6

    def test_identical_is_zero(self) -> None:
        x = jnp.array([0.5, 0.5])

        def psi(z: jax.Array) -> jax.Array:
            return 0.5 * jnp.sum(z**2)

        result = bregman_divergence(x, x, generator=psi)
        assert result == pytest.approx(0.0, abs=1e-5)

    def test_returns_jax_scalar(self) -> None:
        x = jnp.array([1.0])

        def psi(z: jax.Array) -> jax.Array:
            return 0.5 * jnp.sum(z**2)

        result = bregman_divergence(x, x, generator=psi)
        assert isinstance(result, jax.Array)


class TestDivergenceMetricRegistration:
    """Tests for divergence metric registration in MetricRegistry."""

    def test_all_divergence_metrics_registered(self) -> None:
        registry = MetricRegistry()
        expected = [
            "kl_divergence",
            "reverse_kl_divergence",
            "js_divergence",
            "total_variation",
            "hellinger_distance",
            "chi_squared_divergence",
            "renyi_divergence",
            "f_divergence",
            "wasserstein_1d",
            "energy_distance",
            "kolmogorov_smirnov_distance",
            "mmd",
            "mmd_squared_unbiased",
            "sinkhorn_divergence",
            "unbalanced_sinkhorn_divergence",
            "sliced_wasserstein",
            "bregman_divergence",
        ]
        for name in expected:
            assert registry.has(name), f"Metric '{name}' not registered"

    def test_divergence_domain(self) -> None:
        registry = MetricRegistry()
        div_metrics = registry.list_by_domain("divergence")
        assert len(div_metrics) == 17

    def test_the_registered_sliced_wasserstein_uses_a_fixed_projection_set(self) -> None:
        """The registry calls ``fn(predictions, targets)``, so its entry fixes the directions.

        A fixed set makes values from different suite runs comparable, at the price of being
        a pseudometric, which the entry's properties record.
        """

        entry = MetricRegistry().get("sliced_wasserstein")
        assert entry.fn is not None
        x = jax.random.normal(jax.random.key(8), (16, 3))
        y = x + 0.25

        first, second = entry.fn(x, y), entry.fn(x, y)

        assert float(first) == float(second)
        expected = sliced_wasserstein(x, y, key=jax.random.key(SLICED_WASSERSTEIN_REGISTRY_SEED))
        assert float(first) == pytest.approx(float(expected), rel=1e-6)
        assert entry.properties.is_true_metric is False
        assert entry.properties.is_symmetric is True

    def test_all_direction_lower(self) -> None:
        registry = MetricRegistry()
        div_metrics = registry.list_by_domain("divergence")
        for m in div_metrics:
            assert m.direction == MetricDirection.LOWER

    def test_symmetry_flags(self) -> None:
        registry = MetricRegistry()
        assert registry.get("js_divergence").properties.is_symmetric is True
        assert registry.get("kl_divergence").properties.is_symmetric is False
        assert registry.get("total_variation").properties.is_symmetric is True


class TestKolmogorovSmirnovDistance:
    def test_identical_samples_have_zero_distance(self) -> None:
        sample = jnp.array([0.1, 0.5, 0.9, 1.3])
        assert kolmogorov_smirnov_distance(sample, sample) == pytest.approx(0.0, abs=1e-6)

    def test_disjoint_samples_have_distance_one(self) -> None:
        assert kolmogorov_smirnov_distance(
            jnp.array([0.0, 1.0]), jnp.array([5.0, 6.0])
        ) == pytest.approx(1.0, abs=1e-6)

    def test_matches_scipy(self) -> None:
        rng = np.random.default_rng(0)
        a, b = rng.standard_normal(40), rng.standard_normal(55) + 0.3
        assert kolmogorov_smirnov_distance(jnp.asarray(a), jnp.asarray(b)) == pytest.approx(
            stats.ks_2samp(a, b).statistic, abs=1e-6
        )


class TestExpandedDivergencesAndEnergyDistance:
    """Tests for rel_entr KL/JS boundaries, axis/reduction/weights, W_p, and energy_distance."""

    def test_kl_rel_entr_boundaries_log_inputs_and_axis_reductions(self) -> None:
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            # Exact rel_entr boundary: p=0 -> 0, p>0 & q=0 -> +inf, finite gradients at p=0.
            p_zero = jnp.array([0.0, 1.0], dtype=jnp.float64)
            q_half = jnp.array([0.5, 0.5], dtype=jnp.float64)
            assert_forward_error(
                kl_divergence(p_zero, q_half),
                jnp.log(jnp.float64(2.0)),
                condition=5.0,
                what="KL(delta || uniform)",
            )
            assert jnp.all(jnp.isfinite(jax.grad(lambda x: kl_divergence(x, q_half))(p_zero)))
            assert bool(jnp.isposinf(kl_divergence(jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0]))))

            # Batched axis=-1 with reduction="none", weighted reduction, and pre-computed logs.
            p_batch = jnp.array([[0.5, 0.5], [0.2, 0.8]], dtype=jnp.float64)
            q_batch = jnp.array([[0.25, 0.75], [0.5, 0.5]], dtype=jnp.float64)
            per_row = kl_divergence(p_batch, q_batch, axis=-1, reduction="none")
            assert per_row.shape == (2,)
            ref_rows = jnp.stack(
                [kl_divergence(p_batch[0], q_batch[0]), kl_divergence(p_batch[1], q_batch[1])]
            )
            assert_forward_error(per_row, ref_rows, condition=5.0, what="batched KL")
            per_row_log = kl_divergence(
                p_batch,
                q_batch,
                log_p=jnp.log(p_batch),
                log_q=jnp.log(q_batch),
                axis=-1,
                reduction="none",
            )
            assert_forward_error(per_row_log, ref_rows, condition=5.0, what="log-input KL")

            w = jnp.array([1.0, 3.0], dtype=jnp.float64)
            weighted = kl_divergence(p_batch, q_batch, axis=-1, reduction="mean", weights=w)
            assert_forward_error(
                weighted, (ref_rows[0] + 3.0 * ref_rows[1]) / 4.0, condition=5.0, what="weighted KL"
            )
            rev_rows = reverse_kl_divergence(p_batch, q_batch, axis=-1, reduction="none")
            assert_forward_error(
                rev_rows,
                kl_divergence(q_batch, p_batch, axis=-1, reduction="none"),
                condition=5.0,
                what="reverse KL",
            )
            js_rows = js_divergence(p_batch, q_batch, axis=-1, reduction="none")
            m = 0.5 * (p_batch + q_batch)
            js_ref = 0.5 * (
                kl_divergence(p_batch, m, axis=-1, reduction="none")
                + kl_divergence(q_batch, m, axis=-1, reduction="none")
            )
            assert_forward_error(js_rows, js_ref, condition=5.0, what="batched JS")

    def test_wasserstein_1d_higher_order_batched_scale_and_zero_grad(self) -> None:
        def _quantile_wp_oracle_np(p_np: np.ndarray, q_np: np.ndarray, order: float) -> float:
            p_s = np.sort(p_np.astype(np.float64))
            q_s = np.sort(q_np.astype(np.float64))
            n, m = len(p_s), len(q_s)
            grid = np.unique(
                np.concatenate(([0.0], np.arange(1, n) / n, np.arange(1, m) / m, [1.0]))
            )
            du = np.diff(grid)
            mid = 0.5 * (grid[:-1] + grid[1:])
            ip = np.minimum(np.floor(mid * n).astype(np.int64), n - 1)
            iq = np.minimum(np.floor(mid * m).astype(np.int64), m - 1)
            return float(np.sum(du * np.abs(p_s[ip] - q_s[iq]) ** order) ** (1.0 / order))

        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            # Unequal per-pair differences so order-1, 1.5, 2, 3 produce distinct values.
            p_np = np.array([0.0, 1.0, 2.5, 6.0, 6.0], dtype=np.float64)
            q_np = np.array([0.5, 3.0, 2.5, 9.0, 11.0], dtype=np.float64)
            p64 = jnp.asarray(p_np, dtype=jnp.float64)
            q64 = jnp.asarray(q_np, dtype=jnp.float64)

            assert_forward_error(
                wasserstein_1d(p64, q64, order=1.0),
                jnp.float64(stats.wasserstein_distance(p_np, q_np)),
                condition=10.0,
                what="W1 equal-len vs scipy",
            )
            for order in (1.0, 1.5, 2.0, 3.0):
                ref_wp = _quantile_wp_oracle_np(p_np, q_np, order)
                assert_forward_error(
                    wasserstein_1d(p64, q64, order=order),
                    jnp.float64(ref_wp),
                    condition=10.0,
                    what=f"W_{order} equal-len vs quantile oracle",
                )
                assert_forward_error(
                    wasserstein_1d(
                        jnp.asarray(p_np, dtype=jnp.float32),
                        jnp.asarray(q_np, dtype=jnp.float32),
                        order=order,
                    ),
                    jnp.float64(ref_wp),
                    condition=10.0,
                    what=f"W_{order} float32 vs float64 oracle",
                )

            # Unequal sample sizes (with ties) match scipy and quantile oracle.
            u_np = np.array([1.0, 1.0, 3.0, 5.0, 5.0], dtype=np.float64)
            v_np = np.array([1.0, 2.0, 2.0, 4.0, 5.0, 5.0, 6.0], dtype=np.float64)
            assert_forward_error(
                wasserstein_1d(jnp.asarray(u_np), jnp.asarray(v_np), order=1.0),
                jnp.float64(stats.wasserstein_distance(u_np, v_np)),
                condition=10.0,
                what="W1 unequal-len vs scipy",
            )
            for order in (1.5, 2.0, 3.0):
                assert_forward_error(
                    wasserstein_1d(jnp.asarray(u_np), jnp.asarray(v_np), order=order),
                    jnp.float64(_quantile_wp_oracle_np(u_np, v_np, order)),
                    condition=10.0,
                    what=f"W_{order} unequal-len vs quantile oracle",
                )

            # Batched axis=-1 with reduction="none".
            p_b = jnp.stack([p64, p64])
            q_b = jnp.stack([q64, p64])
            w2_rows = wasserstein_1d(p_b, q_b, order=2.0, axis=-1, reduction="none")
            assert_forward_error(
                w2_rows,
                jnp.array([_quantile_wp_oracle_np(p_np, q_np, 2.0), 0.0], dtype=jnp.float64),
                condition=10.0,
                what="W2 batched rows",
            )

            # Zero gradient at identical samples across ALL orders including order=1.0.
            for order in (1.0, 1.5, 2.0, 3.0):
                g_id = jax.grad(lambda a, o=order: wasserstein_1d(a, p64, order=o))(p64)
                assert float(jnp.max(jnp.abs(g_id))) == 0.0

            # Extreme float32 scale: order=1.0 must not overflow on [2e38, 2e38] vs [0, 0].
            huge = jnp.array([2e38, 2e38], dtype=jnp.float32)
            zeros = jnp.array([0.0, 0.0], dtype=jnp.float32)
            assert_forward_error(
                wasserstein_1d(huge, zeros, order=1.0),
                jnp.float64(2e38),
                condition=5.0,
                what="W1 float32 2e38",
            )
            scale = jnp.float32(1e20)
            w2_huge = wasserstein_1d(
                jnp.asarray(p_np, dtype=jnp.float32) * scale,
                jnp.asarray(q_np, dtype=jnp.float32) * scale,
                order=2.0,
            )
            assert_forward_error(
                w2_huge,
                jnp.float64(_quantile_wp_oracle_np(p_np, q_np, 2.0) * 1e20),
                condition=10.0,
                what="W2 at 1e20",
            )

            with pytest.raises(ValueError, match="at least one sample"):
                wasserstein_1d(jnp.zeros((0,), dtype=jnp.float32), zeros)

    def test_energy_distance_exact_beta2_batched_scale_and_ad(self) -> None:
        def _cdist_vstat_oracle(x_np: np.ndarray, y_np: np.ndarray, beta: float) -> float:
            d_xy = float(np.mean(cdist(x_np, y_np) ** beta))
            d_xx = float(np.mean(cdist(x_np, x_np) ** beta))
            d_yy = float(np.mean(cdist(y_np, y_np) ** beta))
            return 2.0 * d_xy - d_xx - d_yy

        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            rng = np.random.default_rng(11)
            # 1D against scipy.stats.energy_distance**2 (with n != m).
            u_1d = rng.normal(size=13)
            v_1d = rng.normal(loc=0.6, scale=1.3, size=19)
            assert_forward_error(
                energy_distance(jnp.asarray(u_1d), jnp.asarray(v_1d), beta=1.0),
                jnp.float64(stats.energy_distance(u_1d, v_1d) ** 2),
                condition=20.0,
                what="1D energy_distance vs scipy**2",
            )

            # Multivariate n != m against independent cdist V-statistic oracle across betas.
            x_np = rng.normal(size=(7, 4))
            y_np = rng.normal(loc=0.4, scale=1.2, size=(11, 4))
            x = jnp.asarray(x_np, dtype=jnp.float64)
            y = jnp.asarray(y_np, dtype=jnp.float64)
            for beta in (0.3, 0.5, 1.0, 1.5, 2.0):
                ref = _cdist_vstat_oracle(x_np, y_np, beta)
                val = energy_distance(x, y, beta=beta)
                assert_forward_error(
                    val,
                    jnp.float64(ref),
                    condition=25.0,
                    what=f"energy_distance beta={beta} vs cdist",
                )
                # Tiled chunk_size matches untiled in value and gradient.
                tiled = energy_distance(x, y, beta=beta, chunk_size=3)
                assert_forward_error(
                    tiled,
                    val,
                    condition=10.0,
                    what=f"energy_distance tiled beta={beta}",
                )
                g_untiled = jax.grad(lambda a, b_exp=beta: energy_distance(a, y, beta=b_exp))(x)
                g_tiled = jax.grad(
                    lambda a, b_exp=beta: energy_distance(a, y, beta=b_exp, chunk_size=3)
                )(x)
                assert_forward_error(
                    g_tiled,
                    g_untiled,
                    condition=10.0,
                    what=f"energy_distance tiled grad beta={beta}",
                )

            # At beta=2, energy distance equals exactly 2 * ||mean(X) - mean(Y)||_2^2.
            mean_diff_sq = jnp.sum((jnp.mean(x, axis=0) - jnp.mean(y, axis=0)) ** 2)
            assert_forward_error(
                energy_distance(x, y, beta=2.0),
                2.0 * mean_diff_sq,
                condition=20.0,
                what="energy_distance beta=2 exact identity",
            )
            assert float(energy_distance(x, x, beta=1.0)) == 0.0
            assert_forward_error(
                energy_distance(x, y, beta=1.0),
                energy_distance(y, x, beta=1.0),
                condition=5.0,
                what="energy_distance symmetry",
            )
            # Batched 3D with chunk_size + jit + finite zero gradient at identical samples.
            xb = jnp.stack([x, x])
            yb = jnp.stack([y[:7], x])
            per_b = jax.jit(
                lambda a, b: energy_distance(a, b, beta=1.0, chunk_size=3, reduction="none")
            )(xb, yb)
            assert per_b.shape == (2,)
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            assert abs(float(per_b[1])) <= 30.0 * float(jnp.max(jnp.abs(x))) * u_64
            assert_forward_error(
                per_b[0], energy_distance(x, y[:7], beta=1.0), condition=10.0, what="batched energy"
            )
            g_zero = jax.grad(lambda a: energy_distance(a, x, beta=1.5))(x)
            assert jnp.all(jnp.isfinite(g_zero))

            # Extreme 1e20 float32 scale invariance without overflow.
            x32 = x.astype(jnp.float32)
            y32 = y.astype(jnp.float32)
            s = jnp.float32(1e20)
            assert_forward_error(
                energy_distance(x32 * s, y32 * s, beta=1.0),
                jnp.float64(_cdist_vstat_oracle(x_np, y_np, 1.0) * 1e20),
                condition=20.0,
                what="energy_distance float32 1e20",
            )

            # Validation on 1D/2D reduction, weights, and chunk_size.
            with pytest.raises(ValueError, match="Unknown reduction"):
                energy_distance(x, y, reduction="bogus")
            with pytest.raises(ValueError, match="weights is only supported"):
                energy_distance(x, y, weights=jnp.ones(1))
            with pytest.raises(ValueError, match="chunk_size"):
                energy_distance(x, y, chunk_size=0)

    def test_energy_distance_chunk_size_validation(self) -> None:
        """energy_distance validates chunk_size via substrax.validation.validate_positive_int."""
        rng = np.random.default_rng(79)
        with jax.enable_x64(True):
            x = jnp.asarray(rng.normal(size=(7, 4)), dtype=jnp.float64)
            y = jnp.asarray(rng.normal(size=(11, 4)), dtype=jnp.float64)
            with pytest.raises(TypeError, match="chunk_size"):
                energy_distance(x, y, chunk_size=True)
            with pytest.raises(TypeError, match="chunk_size"):
                energy_distance(x, y, chunk_size=1.5)  # type: ignore[arg-type]
            assert jnp.array_equal(
                energy_distance(x, y, chunk_size=np.int64(3)),  # type: ignore[arg-type]
                energy_distance(x, y, chunk_size=3),
            )
            chunk_jnp = jnp.int32(3)
            assert jnp.array_equal(
                jax.jit(lambda a, b: energy_distance(a, b, chunk_size=chunk_jnp))(x, y),  # type: ignore[arg-type]
                jax.jit(lambda a, b: energy_distance(a, b, chunk_size=3))(x, y),
            )
            with pytest.raises(TypeError, match="chunk_size"):
                jax.jit(lambda a, b, c: energy_distance(a, b, chunk_size=c))(x, y, chunk_jnp)

    def test_divergence_registry_true_metric_triangle_inequality(self) -> None:
        """Every divergence registered with is_true_metric=True satisfies the triangle inequality."""
        registry = MetricRegistry()
        assert registry.get("energy_distance").properties.is_true_metric is False
        assert registry.get("js_divergence").properties.is_true_metric is False
        assert "Wasserstein-p" in registry.get("wasserstein_1d").description

        # Point masses and half-half mixture catch squared metrics (JS, energy_distance).
        p0 = jnp.array([1.0, 0.0], dtype=jnp.float32)
        p1 = jnp.array([0.0, 1.0], dtype=jnp.float32)
        pmix = jnp.array([0.5, 0.5], dtype=jnp.float32)

        s0 = jnp.array([0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        s1 = jnp.array([1.0, 1.0, 1.0, 1.0], dtype=jnp.float32)
        smix = jnp.array([0.0, 0.0, 1.0, 1.0], dtype=jnp.float32)

        checked = 0
        for entry in registry.list_by_domain("divergence"):
            if not entry.properties.is_true_metric:
                continue
            assert entry.fn is not None
            checked += 1
            if entry.signature.value == "predictions_targets":
                a, b, c = p0, pmix, p1
            else:
                a, b, c = s0, smix, s1
            d_ac = float(entry.fn(a, c))
            d_ab = float(entry.fn(a, b))
            d_bc = float(entry.fn(b, c))
            assert d_ac <= d_ab + d_bc + 1e-5, (
                f"{entry.name} is marked is_true_metric=True but violates triangle inequality: "
                f"d(a,c)={d_ac} > d(a,b)+d(b,c)={d_ab + d_bc}"
            )
        assert checked >= 4

    def test_kl_log_input_boundary_semantics_eps_parity_and_grad(self) -> None:
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
            # p > 0 with q = 0 and eps=None must yield +inf (not negative -ln 2) when log_p is given.
            p_pos = jnp.array([0.5, 0.5], dtype=jnp.float64)
            q_zero = jnp.array([0.0, 1.0], dtype=jnp.float64)
            assert bool(jnp.isposinf(kl_divergence(p_pos, q_zero, log_p=jnp.log(p_pos))))
            assert bool(jnp.isposinf(kl_divergence(p_pos, q_zero)))

            # p = 0 with log_p = -inf must not trigger 0 * (-inf) NaN in primal or grad.
            p_zero = jnp.array([0.0, 1.0], dtype=jnp.float64)
            q_half = jnp.array([0.5, 0.5], dtype=jnp.float64)
            log_p_zero = jnp.log(p_zero)
            log_q_half = jnp.log(q_half)
            with jax.debug_nans(True):
                val = kl_divergence(p_zero, q_half, log_p=log_p_zero, log_q=log_q_half)
                assert_forward_error(
                    val,
                    jnp.log(jnp.float64(2.0)),
                    condition=5.0,
                    what="kl log_p=-inf at p=0",
                )
                g_p = jax.grad(
                    lambda a: kl_divergence(a, q_half, log_p=log_p_zero, log_q=log_q_half)
                )(p_zero)
                assert jnp.all(jnp.isfinite(g_p))
                # Both p=0 and q=0 with log_p=-inf, log_q=-inf.
                q_also_zero = jnp.array([0.0, 1.0], dtype=jnp.float64)
                val_both = kl_divergence(
                    p_zero, q_also_zero, log_p=log_p_zero, log_q=jnp.log(q_also_zero)
                )
                assert float(val_both) == 0.0
                g_both = jax.grad(
                    lambda a: kl_divergence(
                        a, q_also_zero, log_p=log_p_zero, log_q=jnp.log(q_also_zero)
                    )
                )(p_zero)
                assert jnp.all(jnp.isfinite(g_both))

                # eps clipping parity between probability path and log_q path, and non-negativity.
                p_edge = jnp.array([0.0, 1.0], dtype=jnp.float64)
                eps = 1e-4
                prob_val = kl_divergence(p_edge, q_half, eps=eps)
                log_q_val = kl_divergence(p_edge, q_half, log_q=log_q_half, eps=eps)
                assert_forward_error(
                    log_q_val, prob_val, condition=5.0, what="kl eps parity with log_q"
                )
                assert (
                    float(
                        kl_divergence(
                            jnp.array([0.1, 0.9], dtype=jnp.float64),
                            jnp.array([0.0, 1.0], dtype=jnp.float64),
                            eps=0.1,
                        )
                    )
                    >= 0.0
                )
                # Negative inputs yield +inf consistently across rel_entr and log-input paths.
                neg_p = jnp.array([-0.1, 1.1], dtype=jnp.float64)
                assert bool(jnp.isposinf(kl_divergence(neg_p, q_half)))
                assert bool(jnp.isposinf(kl_divergence(neg_p, q_half, log_q=log_q_half)))
