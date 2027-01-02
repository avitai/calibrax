"""Angular margin metric learning losses.

ArcFace and CosFace losses with learnable weight matrices.
Both are nnx.Module subclasses with trainable parameters.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.math import safe_atan2, scaled_norm

from calibrax.metrics._utils import normalize_l2


class ArcFaceLoss(nnx.Module):
    """ArcFace loss with additive angular margin.

    Adds an angular margin penalty to the target class logit in cosine space:
    cos(theta + m) for the target class, cos(theta) for other classes.

    Examples:
        >>> loss_fn = ArcFaceLoss(num_classes=10, embedding_dim=128, rngs=nnx.Rngs(0))
        >>> loss = loss_fn(embeddings, labels)
    """

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int,
        *,
        margin: float = 0.5,
        scale: float = 64.0,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize ArcFace loss.

        Args:
            num_classes: Number of classes.
            embedding_dim: Embedding dimensionality.
            margin: Angular margin in radians.
            scale: Logit scale factor.
            rngs: RNG streams.
        """
        self._margin = margin
        self._scale = scale
        self._weight = nnx.Param(
            jax.random.normal(rngs.params(), (embedding_dim, num_classes)) * 0.01
        )

    def __call__(self, embeddings: jax.Array, labels: jax.Array) -> jax.Array:
        """Compute ArcFace loss.

        Args:
            embeddings: (batch_size, embedding_dim) normalized embeddings.
            labels: (batch_size,) integer class labels.

        Returns:
            Scalar loss value.
        """
        # Normalize embeddings and weights
        emb_norm = normalize_l2(embeddings, axis=-1)
        w_norm = normalize_l2(self._weight[...], axis=0)

        # Cosine similarity for all classes
        cos_theta = jnp.matmul(emb_norm, w_norm, precision=jax.lax.Precision.HIGHEST)

        # Kahan's unit-vector angle for the target class only:
        # theta = 2 * atan2(||e - w_y||, ||e + w_y||) stays accurate near theta = 0.
        target_w = w_norm.T[labels]
        theta_target = emb_norm.dtype.type(2.0) * safe_atan2(
            scaled_norm(emb_norm - target_w, axis=-1),
            scaled_norm(emb_norm + target_w, axis=-1),
        )
        target_cos = jnp.cos(theta_target + self._margin)
        is_target = labels[:, None] == jnp.arange(cos_theta.shape[-1])[None, :]
        target_logits = jnp.where(is_target, target_cos[:, None], cos_theta)

        # Scale and cross-entropy
        logits = target_logits * self._scale
        one_hot = jax.nn.one_hot(labels, cos_theta.shape[-1], dtype=logits.dtype)
        return jnp.mean(-jnp.sum(one_hot * jax.nn.log_softmax(logits, axis=-1), axis=-1))


class CosFaceLoss(nnx.Module):
    """CosFace loss with additive cosine margin.

    Subtracts a margin from the target class cosine similarity:
    cos(theta) - m for the target class.

    Examples:
        >>> loss_fn = CosFaceLoss(num_classes=10, embedding_dim=128, rngs=nnx.Rngs(0))
        >>> loss = loss_fn(embeddings, labels)
    """

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int,
        *,
        margin: float = 0.35,
        scale: float = 64.0,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize CosFace loss.

        Args:
            num_classes: Number of classes.
            embedding_dim: Embedding dimensionality.
            margin: Cosine margin.
            scale: Logit scale factor.
            rngs: RNG streams.
        """
        self._margin = margin
        self._scale = scale
        self._weight = nnx.Param(
            jax.random.normal(rngs.params(), (embedding_dim, num_classes)) * 0.01
        )

    def __call__(self, embeddings: jax.Array, labels: jax.Array) -> jax.Array:
        """Compute CosFace loss.

        Args:
            embeddings: (batch_size, embedding_dim) normalized embeddings.
            labels: (batch_size,) integer class labels.

        Returns:
            Scalar loss value.
        """
        emb_norm = normalize_l2(embeddings, axis=-1)
        w_norm = normalize_l2(self._weight[...], axis=0)

        cos_theta = jnp.matmul(emb_norm, w_norm, precision=jax.lax.Precision.HIGHEST)
        one_hot = jax.nn.one_hot(labels, cos_theta.shape[-1], dtype=cos_theta.dtype)
        target_logits = cos_theta - self._margin * one_hot

        logits = target_logits * self._scale
        return jnp.mean(-jnp.sum(one_hot * jax.nn.log_softmax(logits, axis=-1), axis=-1))
