"""Contrastive metric learning losses.

Includes pair-based, triplet-based, and InfoNCE losses.
All return differentiable JAX arrays for gradient flow.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from substrax.math import masked_mean, pow2_divisor

from calibrax.metrics._utils import normalize_l2
from calibrax.metrics.learning._base import _pairwise_distances, MetricLearningLoss


_MIN_PAIR_BATCH = 2


class ContrastiveLoss(MetricLearningLoss):
    """Pair-based contrastive loss with margin.

    L = y * d^2 + (1-y) * max(0, margin - d)^2

    where y=1 for positive pairs (same class) and y=0 for negative pairs.

    Examples:
        >>> loss_fn = ContrastiveLoss(margin=1.0)
        >>> loss = loss_fn(embeddings, labels)
    """

    def __init__(self, margin: float = 1.0, *, reduction: str = "mean") -> None:
        """Initialize contrastive loss.

        Args:
            margin: Distance margin for negative pairs.
            reduction: Reduction method.
        """
        super().__init__(reduction=reduction)
        self._margin = margin

    def _compute_loss(
        self,
        embeddings: jax.Array,
        labels: jax.Array,
    ) -> jax.Array:
        """Compute contrastive loss for all pairs.

        Args:
            embeddings: (batch_size, dim) embedding vectors.
            labels: (batch_size,) class labels.

        Returns:
            Per-pair loss array.
        """
        n = embeddings.shape[0]
        if n < _MIN_PAIR_BATCH:
            return jnp.zeros((1,), dtype=embeddings.dtype)
        distances = _pairwise_distances(embeddings)

        # Positive/negative masks
        same_class = labels[:, None] == labels[None, :]
        # Upper triangle only (avoid duplicates and self-pairs)
        mask = jnp.triu(jnp.ones((n, n), dtype=bool), k=1)

        zero = distances.dtype.type(0.0)
        one = distances.dtype.type(1.0)
        margin = distances.dtype.type(self._margin)

        # Scale distances by a power of two before squaring and summing so large
        # batch sizes near 1e18 do not overflow the pair sum before averaging.
        max_val = jnp.maximum(jnp.max(jnp.where(mask, distances, zero)), jnp.abs(margin))
        scale = pow2_divisor(max_val)
        inv_scale = one / scale

        d_scaled = distances * inv_scale
        neg_gap_scaled = jnp.maximum(margin - distances, zero) * inv_scale
        pos_loss = jnp.where(same_class, jnp.square(d_scaled), zero)
        neg_loss = jnp.where(~same_class, jnp.square(neg_gap_scaled), zero)

        mean_scaled = masked_mean(pos_loss + neg_loss, mask)
        return ((mean_scaled * scale) * scale)[None]


class TripletMarginLoss(MetricLearningLoss):
    """Triplet loss with margin.

    L = max(0, d(anchor, positive) - d(anchor, negative) + margin)

    Mines all valid triplets from the batch.

    Examples:
        >>> loss_fn = TripletMarginLoss(margin=0.2)
        >>> loss = loss_fn(embeddings, labels)
    """

    def __init__(self, margin: float = 0.2, *, reduction: str = "mean") -> None:
        """Initialize triplet margin loss.

        Args:
            margin: Distance margin.
            reduction: Reduction method.
        """
        super().__init__(reduction=reduction)
        self._margin = margin

    def _compute_loss(
        self,
        embeddings: jax.Array,
        labels: jax.Array,
    ) -> jax.Array:
        """Compute triplet loss for all valid triplets.

        Args:
            embeddings: (batch_size, dim) embedding vectors.
            labels: (batch_size,) class labels.

        Returns:
            Per-triplet loss array (reduced to scalar via batch mean).
        """
        distances = _pairwise_distances(embeddings)

        n = embeddings.shape[0]
        same_class = labels[:, None] == labels[None, :]

        # For each anchor, find positive and negative distances
        # Anchor-positive: same class, not self
        # Anchor-negative: different class
        ap_mask = same_class & ~jnp.eye(n, dtype=bool)
        an_mask = ~same_class

        # Use broadcasting for all triplets
        ap_distances = distances[:, :, None]  # (n, n, 1)
        an_distances = distances[:, None, :]  # (n, 1, n)

        triplet_loss = jnp.maximum(ap_distances - an_distances + self._margin, 0.0)

        # Valid triplet mask: anchor-positive pair AND anchor-negative pair
        valid_mask = ap_mask[:, :, None] & an_mask[:, None, :]
        return masked_mean(triplet_loss, valid_mask)[None]


class NTXentLoss(MetricLearningLoss):
    """Normalized Temperature-scaled Cross Entropy (InfoNCE) loss.

    L = -log(exp(sim(a, p) / t) / sum_{k != a} exp(sim(a, k) / t))

    Temperature-scaled softmax cross-entropy on cosine similarities. Anchors
    without any same-class positive pair in the batch are excluded from the
    reduction: ``reduction="mean"`` averages over anchors that have at least one
    positive pair, ``reduction="sum"`` sums over those anchors, and a batch with
    no positive pairs returns ``0.0`` with zero gradient.

    Examples:
        >>> loss_fn = NTXentLoss(temperature=0.5)
        >>> loss = loss_fn(embeddings, labels)
    """

    def __init__(self, temperature: float = 0.5, *, reduction: str = "mean") -> None:
        """Initialize NT-Xent loss.

        Args:
            temperature: Temperature parameter.
            reduction: Reduction method (``"mean"`` over anchors with a positive
                pair, or ``"sum"`` over those anchors).
        """
        super().__init__(reduction=reduction)
        self._temperature = temperature

    def _anchor_losses(
        self,
        embeddings: jax.Array,
        labels: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute per-anchor losses and the mask of anchors with positives.

        Args:
            embeddings: (batch_size, dim) embedding vectors.
            labels: (batch_size,) class labels.

        Returns:
            Tuple ``(anchor_losses, has_pos)`` of shape ``(batch_size,)``.
        """
        n = embeddings.shape[0]
        if n < _MIN_PAIR_BATCH:
            return jnp.zeros((n,), dtype=embeddings.dtype), jnp.zeros((n,), dtype=bool)

        normalized = normalize_l2(embeddings, axis=-1)
        sim_matrix = (
            jnp.matmul(normalized, normalized.T, precision=jax.lax.Precision.HIGHEST)
            / self._temperature
        )

        not_self = ~jnp.eye(n, dtype=bool)
        same_class = labels[:, None] == labels[None, :]
        pos_mask = same_class & not_self
        has_pos = jnp.any(pos_mask, axis=1)

        log_denom = jax.nn.logsumexp(sim_matrix, axis=1, where=not_self)
        log_num = masked_mean(sim_matrix, pos_mask, axis=1)
        zero = jnp.zeros((), dtype=sim_matrix.dtype)
        anchor_losses = jnp.where(has_pos, -log_num + log_denom, zero)
        return anchor_losses, has_pos

    def _compute_loss(
        self,
        embeddings: jax.Array,
        labels: jax.Array,
    ) -> jax.Array:
        """Compute per-anchor NT-Xent losses.

        Args:
            embeddings: (batch_size, dim) embedding vectors.
            labels: (batch_size,) class labels.

        Returns:
            Per-anchor loss array, zero for anchors without a positive pair.
        """
        anchor_losses, _ = self._anchor_losses(embeddings, labels)
        return anchor_losses

    def __call__(self, embeddings: ArrayLike, labels: ArrayLike) -> jax.Array:
        """Compute the reduced NT-Xent loss over anchors with positives.

        Args:
            embeddings: Batch of embedding vectors (batch_size, embedding_dim).
            labels: Integer class labels (batch_size,).

        Returns:
            Scalar loss value reduced over anchors that have a positive pair,
            or ``0.0`` when no positive pairs exist.
        """
        anchor_losses, has_pos = self._anchor_losses(jnp.asarray(embeddings), jnp.asarray(labels))
        return self._reducer(anchor_losses, mask=has_pos)
