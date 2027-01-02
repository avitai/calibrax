"""Base classes for metric learning losses (Tier 3).

All losses return differentiable JAX arrays for gradient flow.
They learn distance functions via backpropagation on embedding spaces.
"""

from __future__ import annotations

from abc import abstractmethod

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from substrax.math import masked_mean, scaled_norm


def _pairwise_distances(embeddings: jax.Array) -> jax.Array:
    """Compute pairwise Euclidean distances between all embedding pairs.

    Uses :func:`substrax.math.scaled_norm` so extreme embedding scales avoid
    squaring overflow or underflow and coincident points have distance zero with
    zero gradient.

    Args:
        embeddings: (n, dim) embedding matrix.

    Returns:
        (n, n) symmetric distance matrix.
    """
    diff = embeddings[:, None, :] - embeddings[None, :, :]
    return scaled_norm(diff, axis=-1)


class Reducer:
    """Reduction strategy for per-element losses."""

    def __init__(self, reduction: str = "mean") -> None:
        """Initialize reducer.

        Args:
            reduction: Reduction method ("mean" or "sum").

        Raises:
            ValueError: If ``reduction`` is neither ``"mean"`` nor ``"sum"``.
        """
        if reduction not in ("mean", "sum"):
            raise ValueError(f"reduction must be 'mean' or 'sum', got '{reduction}'")
        self._reduction = reduction

    def __call__(self, losses: jax.Array, *, mask: jax.Array | None = None) -> jax.Array:
        """Apply reduction to per-element losses.

        Args:
            losses: Array of per-element loss values.
            mask: Optional boolean mask selecting active elements. When provided,
                ``"mean"`` averages only over active elements (returning ``0.0``
                when none are active) and ``"sum"`` sums only over active elements.

        Returns:
            Reduced scalar loss.
        """
        if mask is not None:
            if self._reduction == "mean":
                return masked_mean(losses, mask)
            return jnp.sum(jnp.where(mask, losses, jnp.zeros((), dtype=losses.dtype)))
        if self._reduction == "mean":
            return jnp.mean(losses)
        return jnp.sum(losses)


class MetricLearningLoss:
    """Abstract base for metric learning losses.

    Subclasses implement _compute_loss to return per-element losses,
    which are then reduced to a scalar via the Reducer.

    Examples:
        >>> class MyLoss(MetricLearningLoss):
        ...     def _compute_loss(self, embeddings, labels):
        ...         return jnp.zeros(embeddings.shape[0])
        >>> loss_fn = MyLoss()
        >>> loss_fn(embeddings, labels)
    """

    def __init__(self, *, reduction: str = "mean") -> None:
        """Initialize metric learning loss.

        Args:
            reduction: Reduction method ("mean" or "sum").
        """
        self._reducer = Reducer(reduction)

    def __call__(self, embeddings: ArrayLike, labels: ArrayLike) -> jax.Array:
        """Compute the metric learning loss.

        Args:
            embeddings: Batch of embedding vectors (batch_size, embedding_dim).
            labels: Integer class labels (batch_size,).

        Returns:
            Scalar loss value as a differentiable JAX array.
        """
        per_element = self._compute_loss(jnp.asarray(embeddings), jnp.asarray(labels))
        return self._reducer(per_element)

    @abstractmethod
    def _compute_loss(self, embeddings: jax.Array, labels: jax.Array) -> jax.Array:
        """Compute per-element losses before reduction.

        Args:
            embeddings: Batch of embedding vectors.
            labels: Integer class labels.

        Returns:
            Per-element loss array.
        """
        ...
