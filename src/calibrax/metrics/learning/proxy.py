"""Proxy-based metric learning losses.

Proxy methods learn class-representative proxy vectors in embedding space.
O(MC) complexity vs O(N^2) for pair-based methods, making them the most
scalable metric learning approach for large class counts.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.math import masked_mean

from calibrax.metrics._utils import normalize_l2
from calibrax.metrics.learning._base import _pairwise_distances


def _softplus_logsumexp(values: jax.Array, mask: jax.Array) -> jax.Array:
    """Compute ``log(1 + sum(exp(values), where=mask))`` along axis 1 without overflow.

    Evaluates ``softplus(logsumexp(values, axis=1, where=mask))`` while supplying a
    finite dummy entry in column 0 for empty rows so ``logsumexp`` never subtracts
    ``-inf`` from ``-inf`` and empty rows return ``0.0`` with zero gradient.

    Args:
        values: (num_classes, batch_size) scaled similarity scores.
        mask: (num_classes, batch_size) boolean inclusion mask.

    Returns:
        (num_classes,) per-class aggregated loss terms.
    """
    zero = jnp.zeros((), dtype=values.dtype)
    if values.shape[1] == 0:
        return jnp.zeros(values.shape[0], dtype=values.dtype)
    has_entries = jnp.any(mask, axis=1)
    first_col = jnp.arange(values.shape[1]) == 0
    safe_mask = mask | ((~has_entries[:, None]) & first_col[None, :])
    safe_values = jnp.where(mask, values, zero)
    lse = jax.nn.logsumexp(safe_values, axis=1, where=safe_mask)
    return jnp.where(has_entries, jax.nn.softplus(lse), zero)


class ProxyNCALoss(nnx.Module):
    """Proxy Neighborhood Component Analysis loss.

    Learns proxy vectors (one per class) and pushes each sample toward
    its class proxy and away from other proxies.

    L = -log(exp(-d(x, p+)) / sum(exp(-d(x, p-))))

    Examples:
        >>> loss_fn = ProxyNCALoss(num_classes=10, embedding_dim=128, rngs=nnx.Rngs(0))
        >>> loss = loss_fn(embeddings, labels)
    """

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize ProxyNCA loss.

        Args:
            num_classes: Number of proxy vectors to learn.
            embedding_dim: Embedding dimensionality.
            rngs: RNG streams.
        """
        self._proxies = nnx.Param(
            jax.random.normal(rngs.params(), (num_classes, embedding_dim)) * 0.01
        )

    def __call__(self, embeddings: jax.Array, labels: jax.Array) -> jax.Array:
        """Compute ProxyNCA loss.

        Args:
            embeddings: (batch_size, embedding_dim) embedding vectors.
            labels: (batch_size,) integer class labels.

        Returns:
            Scalar loss value.
        """
        # Normalize
        emb_norm = normalize_l2(embeddings, axis=-1)
        proxy_norm = normalize_l2(self._proxies[...], axis=-1)

        # Distances to all proxies (batch_size, num_classes)
        distances = _pairwise_distances(emb_norm, proxy_norm)

        # Negative distances for softmax
        neg_distances = -distances

        # Cross-entropy: push toward positive proxy
        log_probs = jax.nn.log_softmax(neg_distances, axis=-1)
        one_hot = jax.nn.one_hot(labels, self._proxies[...].shape[0], dtype=log_probs.dtype)
        loss = -jnp.sum(one_hot * log_probs, axis=-1)

        return jnp.mean(loss)


class ProxyAnchorLoss(nnx.Module):
    """Proxy Anchor loss with smooth hard mining.

    Each proxy acts as an anchor. Aggregates positive/negative samples
    via LogSumExp for smooth hard mining with stable gradients.

    Examples:
        >>> loss_fn = ProxyAnchorLoss(num_classes=10, embedding_dim=128, rngs=nnx.Rngs(0))
        >>> loss = loss_fn(embeddings, labels)
    """

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int,
        *,
        margin: float = 0.1,
        scale: float = 32.0,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize Proxy Anchor loss.

        Args:
            num_classes: Number of proxy vectors.
            embedding_dim: Embedding dimensionality.
            margin: Margin for positive/negative separation.
            scale: Scale factor.
            rngs: RNG streams.
        """
        self._margin = margin
        self._scale = scale
        self._proxies = nnx.Param(
            jax.random.normal(rngs.params(), (num_classes, embedding_dim)) * 0.01
        )

    def __call__(self, embeddings: jax.Array, labels: jax.Array) -> jax.Array:
        """Compute Proxy Anchor loss.

        Args:
            embeddings: (batch_size, embedding_dim) embedding vectors.
            labels: (batch_size,) integer class labels.

        Returns:
            Scalar loss value.
        """
        num_classes = self._proxies[...].shape[0]

        # Normalize
        emb_norm = normalize_l2(embeddings, axis=-1)
        proxy_norm = normalize_l2(self._proxies[...], axis=-1)

        # Cosine similarity (num_classes, batch_size)
        similarity = jnp.matmul(proxy_norm, emb_norm.T, precision=jax.lax.Precision.HIGHEST)

        # For each proxy, compute positive and negative losses
        pos_mask = labels[None, :] == jnp.arange(num_classes)[:, None]
        neg_mask = ~pos_mask

        # Positive loss: log(1 + sum(exp(-scale * (similarity - margin))))
        pos_sim = self._scale * (similarity - self._margin)
        pos_loss = _softplus_logsumexp(-pos_sim, pos_mask)

        # Negative loss: log(1 + sum(exp(scale * (similarity + margin))))
        neg_sim = self._scale * (similarity + self._margin)
        neg_loss = _softplus_logsumexp(neg_sim, neg_mask)

        # Average over classes that have at least one positive sample
        has_positives = jnp.any(pos_mask, axis=1)
        return masked_mean(pos_loss + neg_loss, has_positives)
