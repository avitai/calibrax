"""Kernel objects: Gram matrices against their float64 definitions, and transform behaviour."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from calibrax.metrics.kernels import GaussianKernel, LaplaceKernel, PolynomialKernel


_X = np.random.default_rng(0).normal(size=(17, 5))
_Y = np.random.default_rng(1).normal(size=(13, 5)) + 0.3


def _gaussian(x: np.ndarray, y: np.ndarray, bandwidth: float) -> tuple[np.ndarray, float]:
    """The Gaussian Gram matrix in float64 and its condition in units of the result's rounding.

    ``s = sum_k (x_k - y_k)^2`` sums ``d`` non-negative terms, each rounded about three times, so
    its relative error is at most ``(d + 3) u``; ``exp(-a)`` passes it on multiplied by ``a``.
    """
    exponent = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1) / (2.0 * bandwidth**2)
    return np.exp(-exponent), 1.0 + (x.shape[1] + 4) * float(np.max(exponent))


def _laplace(x: np.ndarray, y: np.ndarray, bandwidth: float) -> tuple[np.ndarray, float]:
    """The Laplace Gram matrix in float64 and its condition, as for ``_gaussian``."""
    exponent = np.sum(np.abs(x[:, None, :] - y[None, :, :]), axis=-1) / bandwidth
    return np.exp(-exponent), 1.0 + (x.shape[1] + 3) * float(np.max(exponent))


def _polynomial(
    x: np.ndarray, y: np.ndarray, degree: int, gamma: float, coef: float
) -> tuple[np.ndarray, float]:
    """``(gamma <x, y> + coef)^degree`` in float64 and its condition.

    The inner product carries ``d u`` of ``sum_k |x_k y_k|``; the power multiplies the base's
    relative error by ``degree``.
    """
    base = gamma * (x @ y.T) + coef
    magnitude = abs(gamma) * (np.abs(x) @ np.abs(y).T) + abs(coef)
    return base**degree, 1.0 + degree * (x.shape[1] + 2) * float(np.max(magnitude / np.abs(base)))


class TestGramMatrices:
    """Each kernel's ``(n, m)`` Gram matrix matches its definition in float64."""

    def test_gaussian(self) -> None:
        reference, condition = _gaussian(_X, _Y, 1.7)
        gram = GaussianKernel(bandwidth=1.7)(
            jnp.asarray(_X, jnp.float32), jnp.asarray(_Y, jnp.float32)
        )
        assert gram.shape == (17, 13)
        assert_forward_error(np.asarray(gram), reference, condition=condition, what="Gaussian Gram")

    def test_laplace(self) -> None:
        reference, condition = _laplace(_X, _Y, 2.5)
        gram = LaplaceKernel(bandwidth=2.5)(
            jnp.asarray(_X, jnp.float32), jnp.asarray(_Y, jnp.float32)
        )
        assert_forward_error(np.asarray(gram), reference, condition=condition, what="Laplace Gram")

    @pytest.mark.parametrize(
        ("degree", "gamma", "coef"), [(3, 0.2, 1.0), (1, 1.0, 0.0), (2, 0.5, 2.0)]
    )
    def test_polynomial(self, degree: int, gamma: float, coef: float) -> None:
        """Degree 1, gamma 1 and coef 0 is the linear kernel."""
        reference, condition = _polynomial(_X, _Y, degree, gamma, coef)
        kernel = PolynomialKernel(degree=degree, gamma=gamma, coef=coef)
        gram = kernel(jnp.asarray(_X, jnp.float32), jnp.asarray(_Y, jnp.float32))
        assert_forward_error(
            np.asarray(gram), reference, condition=condition, what="polynomial Gram"
        )

    def test_polynomial_gamma_defaults_to_one_over_the_dimension(self) -> None:
        """scikit-learn's ``polynomial_kernel`` and the KID kernel take ``gamma = 1 / d``."""
        x = jnp.asarray(_X, jnp.float32)
        default = PolynomialKernel(degree=3)(x, x)
        explicit = PolynomialKernel(degree=3, gamma=1.0 / _X.shape[1], coef=1.0)(x, x)
        assert jnp.array_equal(default, explicit)

    def test_float64_samples_stay_float64(self) -> None:
        with jax.enable_x64(True):
            for kernel in (GaussianKernel(bandwidth=1.0), PolynomialKernel(degree=2)):
                assert kernel(jnp.asarray(_X), jnp.asarray(_Y)).dtype == jnp.float64


class TestTransforms:
    """Hyperparameters are leaves; the polynomial degree is static."""

    def test_one_trace_serves_every_bandwidth_and_a_new_degree_retraces(self) -> None:
        traces: list[int] = []

        @jax.jit
        def gram(kernel: GaussianKernel | PolynomialKernel, x: jax.Array) -> jax.Array:
            traces.append(1)
            return kernel(x, x)

        x = jnp.asarray(_X, jnp.float32)
        gram(GaussianKernel(bandwidth=1.0), x)
        gram(GaussianKernel(bandwidth=3.0), x)
        assert len(traces) == 1
        gram(PolynomialKernel(degree=3, gamma=0.5, coef=1.0), x)
        gram(PolynomialKernel(degree=3, gamma=0.25, coef=2.0), x)
        assert len(traces) == 2
        gram(PolynomialKernel(degree=2, gamma=0.5, coef=1.0), x)
        assert len(traces) == 3

    def test_vmap_over_bandwidths_equals_one_call_each(self) -> None:
        x = jnp.asarray(_X, jnp.float32)
        bandwidths = jnp.asarray([0.5, 1.0, 4.0], jnp.float32)

        batched = jax.jit(jax.vmap(lambda b: GaussianKernel(bandwidth=b)(x, x)))(bandwidths)

        single = jax.jit(lambda b: GaussianKernel(bandwidth=b)(x, x))
        for bandwidth, row in zip(bandwidths, batched, strict=True):
            assert jnp.array_equal(row, single(bandwidth))

    def test_the_bandwidth_gradient_matches_its_derivative(self) -> None:
        """``d/db exp(-s / (2 b^2)) = exp(-s / (2 b^2)) s / b^3``, summed over the matrix."""
        with jax.enable_x64(True):
            bandwidth = 1.3
            squared = np.sum((_X[:, None, :] - _Y[None, :, :]) ** 2, axis=-1)
            terms = np.exp(-squared / (2.0 * bandwidth**2)) * squared / bandwidth**3
            gradient = jax.grad(
                lambda b: jnp.sum(GaussianKernel(bandwidth=b)(jnp.asarray(_X), jnp.asarray(_Y)))
            )(jnp.float64(bandwidth))
            _, condition = _gaussian(_X, _Y, bandwidth)
            assert_forward_error(
                np.asarray(gradient), np.sum(terms), condition=condition + 3.0, what="d/d bandwidth"
            )

    def test_a_module_can_hold_a_kernel_with_array_hyperparameters(self) -> None:
        """A kernel is registered as NNX data, so a module may keep one and pass through nnx.jit."""

        class Holder(nnx.Module):
            def __init__(self) -> None:
                self.kernel = GaussianKernel(bandwidth=jnp.asarray(2.0))

            def __call__(self, x: jax.Array) -> jax.Array:
                return self.kernel(x, x)

        holder = Holder()
        x = jnp.asarray(_X, jnp.float32)
        reference = jax.jit(lambda kernel, v: kernel(v, v))(holder.kernel, x)
        assert jnp.array_equal(nnx.jit(lambda module, v: module(v))(holder, x), reference)
