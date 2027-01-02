"""Contrastive metric learning losses.

Includes pair-based, triplet-based, and InfoNCE losses.
All return differentiable JAX arrays for gradient flow.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from substrax.math import masked_mean, pow2_divisor, working_float_dtype

from calibrax.metrics._utils import normalize_l2
from calibrax.metrics.learning._base import _pairwise_distances, MetricLearningLoss
from calibrax.metrics.learning.miners import MinedIndices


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

    def _scaled_pair_losses(
        self,
        embeddings: jax.Array,
        labels: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Compute power-of-two scaled per-pair losses, active mask, and scale factor.

        Args:
            embeddings: (batch_size, dim) embedding vectors.
            labels: (batch_size,) class labels.

        Returns:
            Tuple ``(pair_losses_scaled, mask, scale)``.
        """
        n = embeddings.shape[0]
        zero = jnp.zeros((), dtype=embeddings.dtype)
        one = jnp.ones((), dtype=embeddings.dtype)
        if n < _MIN_PAIR_BATCH:
            return jnp.zeros((n, n), dtype=embeddings.dtype), jnp.zeros((n, n), dtype=bool), one

        distances = _pairwise_distances(embeddings)

        # Positive/negative masks
        same_class = labels[:, None] == labels[None, :]
        # Upper triangle only (avoid duplicates and self-pairs)
        mask = jnp.triu(jnp.ones((n, n), dtype=bool), k=1)

        margin = distances.dtype.type(self._margin)

        # Scale distances by a power of two before squaring and reducing so large
        # batch sizes near 1e18 do not overflow intermediate pair sums.
        max_val = jnp.maximum(jnp.max(jnp.where(mask, distances, zero)), jnp.abs(margin))
        scale = pow2_divisor(max_val)
        inv_scale = one / scale

        d_scaled = distances * inv_scale
        neg_gap_scaled = jnp.maximum(margin - distances, zero) * inv_scale
        pos_loss = jnp.where(same_class, jnp.square(d_scaled), zero)
        neg_loss = jnp.where(~same_class, jnp.square(neg_gap_scaled), zero)
        return pos_loss + neg_loss, mask, scale

    def _compute_loss(
        self,
        embeddings: jax.Array,
        labels: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute per-pair contrastive losses and the upper-triangle pair mask.

        Args:
            embeddings: (batch_size, dim) embedding vectors.
            labels: (batch_size,) class labels.

        Returns:
            Tuple ``(pair_losses, mask)`` of shape ``(batch_size, batch_size)``.
        """
        pair_losses_scaled, mask, scale = self._scaled_pair_losses(embeddings, labels)
        return (pair_losses_scaled * scale) * scale, mask

    def _compute_and_reduce(self, embeddings: jax.Array, labels: jax.Array) -> jax.Array:
        """Reduce scaled per-pair losses and restore the squared power-of-two scale.

        Args:
            embeddings: (batch_size, dim) embedding vectors.
            labels: (batch_size,) class labels.

        Returns:
            Reduced scalar contrastive loss.
        """
        pair_losses_scaled, mask, scale = self._scaled_pair_losses(embeddings, labels)
        reduced_scaled = self._reducer(pair_losses_scaled, mask=mask)
        return (reduced_scaled * scale) * scale


class TripletMarginLoss(MetricLearningLoss):
    """Triplet loss with margin.

    L = max(0, d(anchor, positive) - d(anchor, negative) + margin)

    Accepts either ``(embeddings, labels)`` to evaluate all valid triplets in
    the batch, or ``(embeddings, mined=mined)`` to evaluate a fixed-shape
    ``MinedIndices`` selection produced by a triplet miner.

    Examples:
        >>> loss_fn = TripletMarginLoss(margin=0.2)
        >>> loss = loss_fn(embeddings, labels)
        >>> mined = HardNegativeMiner().mine(embeddings, labels)
        >>> loss = loss_fn(embeddings, mined=mined)
    """

    def __init__(self, margin: float = 0.2, *, reduction: str = "mean") -> None:
        """Initialize triplet margin loss.

        Args:
            margin: Distance margin.
            reduction: Reduction method.
        """
        super().__init__(reduction=reduction)
        self._margin = margin

    def __call__(
        self,
        embeddings: ArrayLike,
        labels: ArrayLike | None = None,
        *,
        mined: MinedIndices | None = None,
    ) -> jax.Array:
        """Compute triplet margin loss from class labels or mined triplets.

        Promotes narrow floating inputs (such as ``bfloat16`` or ``float16``) to
        :func:`substrax.math.working_float_dtype` (at least ``float32``) before
        computing distances and reducing over valid triplets.

        Args:
            embeddings: Batch of embedding vectors ``(batch_size, embedding_dim)``.
            labels: Integer class labels ``(batch_size,)`` for all-triplets mode.
                Mutually exclusive with ``mined``.
            mined: Fixed-shape ``MinedIndices`` from a triplet miner. Mutually
                exclusive with ``labels``.

        Returns:
            Scalar loss value as a differentiable JAX array.

        Raises:
            ValueError: If neither or both of ``labels`` and ``mined`` are provided.
        """
        if mined is not None:
            if labels is not None:
                raise ValueError("Pass either labels or mined, not both.")
            emb = jnp.asarray(embeddings)
            work_dtype = working_float_dtype(emb.dtype)
            if emb.dtype != work_dtype:
                emb = emb.astype(work_dtype)
            return self._compute_mined_loss(emb, mined)
        if labels is None:
            raise ValueError("Either labels or mined must be provided.")
        return super().__call__(embeddings, labels)

    def _compute_mined_loss(
        self,
        embeddings: jax.Array,
        mined: MinedIndices,
    ) -> jax.Array:
        """Compute triplet margin loss on fixed-shape mined triplets.

        Computes the chunked pairwise distance matrix once via
        :func:`_pairwise_distances` and gathers anchor-positive and
        anchor-negative distances by index, avoiding ``O(n^2 * dim)`` per-slot
        row copies.

        Args:
            embeddings: ``(batch_size, dim)`` embedding vectors in working dtype.
            mined: Fixed-shape mined triplet indices and validity mask.

        Returns:
            Reduced scalar loss over valid mined triplets, or ``0.0`` with zero
            gradient when no valid triplets exist.
        """
        distances = _pairwise_distances(embeddings)
        ap_dist = distances[mined.anchors, mined.positives]
        an_dist = distances[mined.anchors, mined.negatives]
        zero = jnp.zeros((), dtype=distances.dtype)
        per_triplet = jnp.maximum(ap_dist - an_dist + self._margin, zero)
        return self._reducer(per_triplet, mask=jnp.asarray(mined.valid, dtype=bool))

    def _compute_loss(
        self,
        embeddings: jax.Array,
        labels: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute per-triplet losses and the valid-triplet mask.

        Args:
            embeddings: (batch_size, dim) embedding vectors.
            labels: (batch_size,) class labels.

        Returns:
            Tuple ``(triplet_loss, valid_mask)`` of shape ``(batch_size, batch_size, batch_size)``.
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
        return triplet_loss, valid_mask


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

    def _compute_loss(
        self,
        embeddings: jax.Array,
        labels: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute per-anchor NT-Xent losses and the mask of anchors with positives.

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
