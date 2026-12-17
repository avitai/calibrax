"""Positive-definite kernels on sample matrices, as pytrees.

A kernel called on ``(n, d)`` and ``(m, d)`` samples returns the ``(n, m)`` Gram matrix. Each
kernel is a frozen dataclass registered with ``jax.tree_util.register_dataclass``: its
hyperparameters are leaves, so a kernel passes through ``jit``, ``vmap`` and ``grad`` like an
array and one compiled function serves every bandwidth, while a structural choice (the
polynomial degree) is a static field that selects the compiled function. OTT-JAX's cost
functions and tinygp's kernels are pytrees for the same reason. Each class is also registered as
Flax NNX data, so a module may hold one. The formulas are scikit-learn's ``metrics.pairwise``
kernels.

Distances are formed from coordinate differences, not as ``|x|^2 + |y|^2 - 2 <x, y>``: that
expansion cancels when the samples share a large offset (in float32 an offset of 1000 costs
three digits of MMD), and the difference form is exact for coincident points.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import ArrayLike


class Kernel(Protocol):
    """A kernel: a pytree callable mapping ``(n, d)`` and ``(m, d)`` samples to ``(n, m)``."""

    def __call__(self, x: jax.Array, y: jax.Array) -> jax.Array:
        """The Gram matrix of ``x`` against ``y``."""
        ...


def _differences(x: jax.Array, y: jax.Array) -> jax.Array:
    """Pairwise coordinate differences, shape ``(n, m, d)``; under ``jit`` XLA fuses them away."""
    return x[:, None, :] - y[None, :, :]


@nnx.register_data_type
@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class GaussianKernel:
    """``k(x, y) = exp(-|x - y|^2 / (2 bandwidth^2))``, characteristic on ``R^d``.

    Attributes:
        bandwidth: The length scale, positive.
    """

    bandwidth: ArrayLike

    def __call__(self, x: jax.Array, y: jax.Array) -> jax.Array:
        """The Gram matrix of ``x`` against ``y``.

        Args:
            x: Samples, shape ``(n, d)``.
            y: Samples, shape ``(m, d)``.

        Returns:
            The ``(n, m)`` kernel values.
        """
        squared = jnp.sum(jnp.square(_differences(x, y)), axis=-1)
        return jnp.exp(-squared / (2.0 * jnp.square(self.bandwidth)))


@nnx.register_data_type
@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class LaplaceKernel:
    """``k(x, y) = exp(-|x - y|_1 / bandwidth)``, characteristic on ``R^d``.

    Attributes:
        bandwidth: The length scale, positive.
    """

    bandwidth: ArrayLike

    def __call__(self, x: jax.Array, y: jax.Array) -> jax.Array:
        """The Gram matrix of ``x`` against ``y``.

        Args:
            x: Samples, shape ``(n, d)``.
            y: Samples, shape ``(m, d)``.

        Returns:
            The ``(n, m)`` kernel values.
        """
        distance = jnp.sum(jnp.abs(_differences(x, y)), axis=-1)
        return jnp.exp(-distance / self.bandwidth)


@nnx.register_data_type
@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class PolynomialKernel:
    """``k(x, y) = (gamma <x, y> + coef)^degree``; not characteristic.

    The defaults are scikit-learn's ``polynomial_kernel`` and the KID kernel of Binkowski et al.
    (2018): degree 3, ``gamma = 1 / d``, ``coef = 1``. Degree 1 with gamma 1 and coef 0 is the
    linear kernel. The inner products run at full float32 precision on every backend.

    Attributes:
        degree: The power, a positive integer; static, so each degree compiles once.
        gamma: The inner product's scale; ``None`` takes ``1 / d``.
        coef: The constant added before the power.
    """

    degree: int = field(default=3, metadata={"static": True})
    gamma: ArrayLike | None = None
    coef: ArrayLike = 1.0

    def __call__(self, x: jax.Array, y: jax.Array) -> jax.Array:
        """The Gram matrix of ``x`` against ``y``.

        Args:
            x: Samples, shape ``(n, d)``.
            y: Samples, shape ``(m, d)``.

        Returns:
            The ``(n, m)`` kernel values.
        """
        gamma = 1.0 / x.shape[-1] if self.gamma is None else self.gamma
        inner = jnp.matmul(x, y.T, precision=jax.lax.Precision.HIGHEST)
        return jnp.power(gamma * inner + self.coef, self.degree)
