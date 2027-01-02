"""Base classes for metric learning losses (Tier 3).

All losses return differentiable JAX arrays for gradient flow.
They learn distance functions via backpropagation on embedding spaces.
"""

from __future__ import annotations

from abc import abstractmethod

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from substrax.control_flow import map_in_chunks
from substrax.math import masked_mean, pow2_divisor, safe_norm, working_float_dtype


_DISTANCE_CHUNK_SIZE = 64


def _pairwise_distances(
    x: jax.Array,
    y: jax.Array | None = None,
    *,
    chunk_size: int = _DISTANCE_CHUNK_SIZE,
) -> jax.Array:
    """Compute pairwise Euclidean distances over row chunks with whole-batch scaling.

    Scales ``x`` and ``y`` once by a shared power of two (:func:`substrax.math.pow2_divisor`)
    before evaluating :func:`substrax.math.safe_norm` over row chunks with
    :func:`substrax.control_flow.map_in_chunks`. Temporary memory scales with
    ``chunk_size * y.shape[0] * dim`` rather than materializing the full
    ``(x.shape[0], y.shape[0], dim)`` difference tensor, extreme batch scales avoid
    squaring overflow or underflow, coincident points have distance zero with zero
    gradient, and a single non-finite row leaves distances between finite rows unchanged.

    Two points roughly ``1e-22`` times closer together than the largest entry in the batch
    flush to distance ``0`` on CPU because the scaled squared difference underflows; that
    is negligible for metric learning losses and avoids per-pair max-reduction overhead.

    Args:
        x: (n, dim) embedding matrix.
        y: Optional (m, dim) target embedding matrix. Defaults to ``x``.
        chunk_size: Number of rows of ``x`` processed per chunk (default ``64``).

    Returns:
        (n, m) matrix of Euclidean distances.
    """
    other = x if y is None else y
    out_dtype = working_float_dtype(x.dtype, other.dtype)
    if x.shape[0] == 0 or other.shape[0] == 0:
        return jnp.empty((x.shape[0], other.shape[0]), dtype=out_dtype)
    scale = pow2_divisor(jnp.maximum(jnp.max(jnp.abs(x)), jnp.max(jnp.abs(other))))
    return scale * map_in_chunks(
        lambda row, others: safe_norm(row - others, axis=-1),
        x / scale,
        min(chunk_size, x.shape[0]),
        shared=other / scale,
    )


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

        Promotes narrow floating inputs (such as ``bfloat16`` or ``float16``) to
        :func:`substrax.math.working_float_dtype` (at least ``float32``) before
        computing element losses and applying the configured reduction.

        Args:
            embeddings: Batch of embedding vectors (batch_size, embedding_dim).
            labels: Integer class labels (batch_size,).

        Returns:
            Scalar loss value as a differentiable JAX array.
        """
        emb = jnp.asarray(embeddings)
        work_dtype = working_float_dtype(emb.dtype)
        if emb.dtype != work_dtype:
            emb = emb.astype(work_dtype)
        return self._compute_and_reduce(emb, jnp.asarray(labels))

    def _compute_and_reduce(self, embeddings: jax.Array, labels: jax.Array) -> jax.Array:
        """Compute per-element losses and apply the configured reduction.

        Args:
            embeddings: Promoted embedding vectors (batch_size, embedding_dim).
            labels: Integer class labels (batch_size,).

        Returns:
            Reduced scalar loss.
        """
        result = self._compute_loss(embeddings, labels)
        if isinstance(result, tuple):
            per_element, mask = result
            return self._reducer(per_element, mask=mask)
        return self._reducer(result)

    @abstractmethod
    def _compute_loss(
        self,
        embeddings: jax.Array,
        labels: jax.Array,
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
        """Compute per-element losses (and optional active mask) before reduction.

        Args:
            embeddings: Batch of embedding vectors.
            labels: Integer class labels.

        Returns:
            Per-element loss array, or ``(losses, mask)`` tuple for masked reduction.
        """
        ...
