"""Metric learning miners for triplet selection.

Miners identify informative triplets (anchor, positive, negative) from a batch
as fixed-shape pytrees with a validity mask so selection composes with
``jax.jit``, ``jax.vmap``, ``jax.lax.scan``, and Flax NNX training steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import nnx
from jax.typing import ArrayLike
from substrax.math import working_float_dtype

from calibrax.metrics.learning._base import _pairwise_distances


@nnx.register_data_type
@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class MinedIndices:
    """Fixed-shape indices and validity mask for mined triplets.

    Each field has length ``n * n`` for a batch of ``n`` samples, ordered
    row-major by ``(anchor, positive)`` pair. Entries where ``valid`` is
    ``False`` carry placeholder indices within ``[0, n)`` and are masked out
    by downstream losses.

    Attributes:
        anchors: Anchor sample indices.
        positives: Positive sample indices (same class as anchor when valid).
        negatives: Negative sample indices (different class from anchor when valid).
        valid: Boolean validity mask selecting active triplets.
    """

    anchors: jax.Array
    positives: jax.Array
    negatives: jax.Array
    valid: jax.Array


def _empty_mined_indices() -> MinedIndices:
    """Return an empty fixed-shape ``MinedIndices`` pytree for zero-length batches."""
    empty_idx = jnp.empty((0,), dtype=jnp.int32)
    return MinedIndices(
        anchors=empty_idx,
        positives=empty_idx,
        negatives=empty_idx,
        valid=jnp.empty((0,), dtype=bool),
    )


def _pair_grid(n: int) -> tuple[jax.Array, jax.Array]:
    """Build flattened row-major ``(anchor, positive)`` index vectors for ``n`` samples."""
    idx = jnp.arange(n, dtype=jnp.int32)
    anchors = jnp.broadcast_to(idx[:, None], (n, n)).reshape(-1)
    positives = jnp.broadcast_to(idx[None, :], (n, n)).reshape(-1)
    return anchors, positives


def _promote_for_mining(embeddings: ArrayLike) -> jax.Array:
    """Convert embeddings to at least ``float32`` working dtype with gradients stopped."""
    emb = jnp.asarray(embeddings)
    work_dtype = working_float_dtype(emb.dtype)
    if emb.dtype != work_dtype:
        emb = emb.astype(work_dtype)
    return jax.lax.stop_gradient(emb)


class HardNegativeMiner:
    """Mines hardest negatives: closest embedding from a different class.

    For each anchor-positive pair, selects the negative with minimum Euclidean
    distance to the anchor (breaking exact ties by lowest index).

    Examples:
        >>> miner = HardNegativeMiner()
        >>> indices = miner.mine(embeddings, labels)
    """

    def mine(self, embeddings: ArrayLike, labels: ArrayLike) -> MinedIndices:
        """Mine hard negative triplets with fixed-shape masked output.

        Args:
            embeddings: ``(batch_size, dim)`` embedding vectors.
            labels: ``(batch_size,)`` integer class labels.

        Returns:
            Fixed-shape ``MinedIndices`` pytree with one slot per
            ``(anchor, positive)`` pair and boolean ``valid`` mask.
        """
        emb = _promote_for_mining(embeddings)
        lbl = jnp.asarray(labels)
        n = emb.shape[0]
        if n == 0:
            return _empty_mined_indices()

        distances = jax.lax.stop_gradient(_pairwise_distances(emb))
        same_class = lbl[:, None] == lbl[None, :]
        diff_class = ~same_class

        neg_distances = jnp.where(diff_class, distances, jnp.inf)
        hard_neg = jnp.argmin(neg_distances, axis=1).astype(jnp.int32)
        has_neg = jnp.any(diff_class, axis=1)
        pos_mask = same_class & ~jnp.eye(n, dtype=bool)

        anchors, positives = _pair_grid(n)
        negatives = jnp.broadcast_to(hard_neg[:, None], (n, n)).reshape(-1)
        valid = (pos_mask & has_neg[:, None]).reshape(-1)

        return MinedIndices(
            anchors=anchors,
            positives=positives,
            negatives=negatives,
            valid=valid,
        )


class SemiHardMiner:
    """Mines semi-hard negatives: farther than positive but within margin.

    Semi-hard negatives satisfy ``d(a, p) < d(a, n) < d(a, p) + margin``
    (Schroff, Kalenichenko, and Philbin 2015). For each anchor, negative
    distances are sorted once in ``O(n^2 log n)`` time and ``O(n^2)`` memory,
    then queried with ``searchsorted(..., side="right")`` to select the closest
    semi-hard negative (breaking exact ties by lowest index). Pairs with
    non-finite distances remain valid so downstream losses report ``NaN``
    rather than hiding corrupt embeddings.

    Examples:
        >>> miner = SemiHardMiner(margin=1.0)
        >>> indices = miner.mine(embeddings, labels)
    """

    def __init__(self, margin: float = 1.0) -> None:
        """Initialize semi-hard miner.

        Args:
            margin: Distance margin for the semi-hard window.
        """
        self._margin = margin

    def mine(self, embeddings: ArrayLike, labels: ArrayLike) -> MinedIndices:
        """Mine semi-hard negative triplets with fixed-shape masked output.

        Args:
            embeddings: ``(batch_size, dim)`` embedding vectors.
            labels: ``(batch_size,)`` integer class labels.

        Returns:
            Fixed-shape ``MinedIndices`` pytree with one slot per
            ``(anchor, positive)`` pair and boolean ``valid`` mask.
        """
        emb = _promote_for_mining(embeddings)
        lbl = jnp.asarray(labels)
        n = emb.shape[0]
        if n == 0:
            return _empty_mined_indices()

        distances = jax.lax.stop_gradient(_pairwise_distances(emb))
        same_class = lbl[:, None] == lbl[None, :]
        diff_class = ~same_class

        neg_distances = jnp.where(diff_class, distances, jnp.inf)
        order = jnp.argsort(neg_distances, axis=1, stable=True)
        sorted_neg_dists = jnp.take_along_axis(neg_distances, order, axis=1)

        raw_pos = jax.vmap(
            lambda row_dists, queries: jnp.searchsorted(row_dists, queries, side="right")
        )(sorted_neg_dists, distances)
        in_bounds = raw_pos < n
        safe_pos = jnp.minimum(raw_pos, n - 1)

        neg_indices = jnp.take_along_axis(order, safe_pos, axis=1).astype(jnp.int32)
        neg_dists = jnp.take_along_axis(sorted_neg_dists, safe_pos, axis=1)
        is_neg = jnp.take_along_axis(diff_class, neg_indices, axis=1)

        pos_mask = same_class & ~jnp.eye(n, dtype=bool)
        has_neg = jnp.any(diff_class, axis=1)
        window = (
            pos_mask
            & in_bounds
            & is_neg
            & (neg_dists > distances)
            & (neg_dists < distances + self._margin)
        )
        valid_matrix = window | (pos_mask & has_neg[:, None] & ~jnp.isfinite(distances))

        anchors, positives = _pair_grid(n)
        return MinedIndices(
            anchors=anchors,
            positives=positives,
            negatives=neg_indices.reshape(-1),
            valid=valid_matrix.reshape(-1),
        )
