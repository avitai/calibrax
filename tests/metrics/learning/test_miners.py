"""Tests for metric learning miners."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing import TraceCounter

from calibrax.metrics.learning.miners import (
    HardNegativeMiner,
    MinedIndices,
    SemiHardMiner,
)


def _reference_hard_triplets(
    embeddings: np.ndarray,
    labels: np.ndarray,
) -> list[tuple[int, int, int]]:
    """Brute-force hard-negative reference written from the definition."""
    emb = np.asarray(embeddings, dtype=np.float64)
    lbl = np.asarray(labels)
    n = emb.shape[0]
    dists = np.linalg.norm(emb[:, None, :] - emb[None, :, :], axis=-1)
    triplets: list[tuple[int, int, int]] = []
    for anchor in range(n):
        positives = [p for p in range(n) if p != anchor and lbl[p] == lbl[anchor]]
        negatives = [neg for neg in range(n) if lbl[neg] != lbl[anchor]]
        if not positives or not negatives:
            continue
        hard_neg = min(negatives, key=lambda neg: (dists[anchor, neg], neg))
        for pos in positives:
            triplets.append((anchor, pos, hard_neg))
    return triplets


def _reference_semi_hard_triplets(
    embeddings: np.ndarray,
    labels: np.ndarray,
    margin: float,
) -> list[tuple[int, int, int]]:
    """Brute-force semi-hard reference written from the definition."""
    emb = np.asarray(embeddings, dtype=np.float64)
    lbl = np.asarray(labels)
    n = emb.shape[0]
    dists = np.linalg.norm(emb[:, None, :] - emb[None, :, :], axis=-1)
    triplets: list[tuple[int, int, int]] = []
    for anchor in range(n):
        positives = [p for p in range(n) if p != anchor and lbl[p] == lbl[anchor]]
        negatives = [neg for neg in range(n) if lbl[neg] != lbl[anchor]]
        if not positives or not negatives:
            continue
        for pos in positives:
            d_ap = dists[anchor, pos]
            candidates = [neg for neg in negatives if d_ap < dists[anchor, neg] < d_ap + margin]
            if not candidates:
                continue
            chosen = min(candidates, key=lambda neg: (dists[anchor, neg], neg))
            triplets.append((anchor, pos, chosen))
    return triplets


def _extract_valid_triplets(mined: MinedIndices) -> list[tuple[int, int, int]]:
    """Extract ordered valid (anchor, positive, negative) tuples from fixed-shape output."""
    valid = np.asarray(mined.valid, dtype=bool)
    anchors = np.asarray(mined.anchors)[valid]
    positives = np.asarray(mined.positives)[valid]
    negatives = np.asarray(mined.negatives)[valid]
    return [(int(a), int(p), int(n)) for a, p, n in zip(anchors, positives, negatives, strict=True)]


class TestMinedIndices:
    """Tests for MinedIndices pytree dataclass."""

    def test_is_frozen_and_registered_pytree(self) -> None:
        indices = MinedIndices(
            anchors=jnp.array([0], dtype=jnp.int32),
            positives=jnp.array([1], dtype=jnp.int32),
            negatives=jnp.array([2], dtype=jnp.int32),
            valid=jnp.array([True]),
        )
        assert indices.anchors.shape == (1,)
        assert indices.positives.shape == (1,)
        assert indices.negatives.shape == (1,)
        assert indices.valid.shape == (1,)
        assert indices.valid.dtype == jnp.bool_

        with pytest.raises(FrozenInstanceError):
            indices.valid = jnp.array([False])  # type: ignore[misc]

        leaves, treedef = jax.tree_util.tree_flatten(indices)
        assert len(leaves) == 4
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
        assert isinstance(rebuilt, MinedIndices)
        assert jnp.array_equal(rebuilt.anchors, indices.anchors)
        assert jnp.array_equal(rebuilt.positives, indices.positives)
        assert jnp.array_equal(rebuilt.negatives, indices.negatives)
        assert jnp.array_equal(rebuilt.valid, indices.valid)
        assert nnx.is_data(indices)


class TestHardNegativeMiner:
    """Tests for HardNegativeMiner."""

    def test_returns_fixed_shape_mined_indices(self) -> None:
        miner = HardNegativeMiner()
        embeddings = jnp.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
        labels = jnp.array([0, 0, 1, 1])
        result = miner.mine(embeddings, labels)
        assert isinstance(result, MinedIndices)
        assert result.anchors.shape == (16,)
        assert result.positives.shape == (16,)
        assert result.negatives.shape == (16,)
        assert result.valid.shape == (16,)
        assert result.valid.dtype == jnp.bool_
        assert int(jnp.sum(result.valid)) == 4

    @pytest.mark.parametrize("n", [8, 32, 128, 135])
    def test_matches_reference_random_batches(self, n: int) -> None:
        miner = HardNegativeMiner()
        key = jax.random.key(n)
        key_emb, key_lbl = jax.random.split(key)
        embeddings = jax.random.normal(key_emb, (n, 16))
        labels = jax.random.randint(key_lbl, (n,), 0, 6)

        result = miner.mine(embeddings, labels)
        assert result.anchors.shape == (n * n,)
        assert result.valid.shape == (n * n,)
        expected = _reference_hard_triplets(np.asarray(embeddings), np.asarray(labels))
        assert _extract_valid_triplets(result) == expected

    def test_matches_reference_with_exact_ties(self) -> None:
        """Exact distance ties select the lowest negative index."""
        miner = HardNegativeMiner()
        # Anchor 0 at (0, 0), positive 1 at (1, 0).
        # Negatives 2 at (0, 2) and 3 at (0, -2) are equidistant (distance 2.0) from anchor 0.
        # Negative 4 at (0, 5) is farther.
        embeddings = jnp.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 2.0],
                [0.0, -2.0],
                [0.0, 5.0],
            ]
        )
        labels = jnp.array([0, 0, 1, 1, 1])
        result = miner.mine(embeddings, labels)
        expected = _reference_hard_triplets(np.asarray(embeddings), np.asarray(labels))
        actual = _extract_valid_triplets(result)
        assert actual == expected
        # Anchor 0 paired with positive 1 must pick negative 2 (lowest tied index).
        assert (0, 1, 2) in actual

    def test_single_class_returns_all_invalid(self) -> None:
        miner = HardNegativeMiner()
        embeddings = jnp.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        labels = jnp.array([0, 0, 0])
        result = miner.mine(embeddings, labels)
        assert result.anchors.shape == (9,)
        assert result.valid.shape == (9,)
        assert not bool(jnp.any(result.valid))
        assert _extract_valid_triplets(result) == []

    def test_anchor_without_positive_excluded(self) -> None:
        miner = HardNegativeMiner()
        embeddings = jnp.array(
            [
                [0.0, 0.0],
                [0.5, 0.0],
                [1.0, 0.0],  # singleton class 1
                [4.0, 0.0],
                [4.2, 0.0],
            ]
        )
        labels = jnp.array([0, 0, 1, 2, 2])
        result = miner.mine(embeddings, labels)
        actual = _extract_valid_triplets(result)
        expected = _reference_hard_triplets(np.asarray(embeddings), np.asarray(labels))
        assert actual == expected
        assert all(anchor != 2 for anchor, _, _ in actual)

    def test_empty_and_singleton_batches(self) -> None:
        miner = HardNegativeMiner()
        empty_res = miner.mine(jnp.zeros((0, 4)), jnp.zeros((0,), dtype=jnp.int32))
        assert empty_res.anchors.shape == (0,)
        assert empty_res.positives.shape == (0,)
        assert empty_res.negatives.shape == (0,)
        assert empty_res.valid.shape == (0,)

        single_res = miner.mine(jnp.zeros((1, 4)), jnp.array([0]))
        assert single_res.anchors.shape == (1,)
        assert single_res.valid.shape == (1,)
        assert not bool(jnp.any(single_res.valid))

    @pytest.mark.parametrize("scale", [1e-20, 1e20])
    def test_extreme_scale_invariance(self, scale: float) -> None:
        miner = HardNegativeMiner()
        key_emb, key_lbl = jax.random.split(jax.random.key(7))
        embeddings = jax.random.normal(key_emb, (16, 8))
        labels = jax.random.randint(key_lbl, (16,), 0, 4)

        base = _extract_valid_triplets(miner.mine(embeddings, labels))
        scaled = _extract_valid_triplets(miner.mine(embeddings * scale, labels))
        assert scaled == base

    def test_jit_single_trace(self) -> None:
        miner = HardNegativeMiner()
        counter = TraceCounter()
        compiled = jax.jit(counter.wrap(miner.mine))

        key = jax.random.key(11)
        k1, k2 = jax.random.split(key)
        emb1 = jax.random.normal(k1, (16, 8))
        emb2 = jax.random.normal(k2, (16, 8))
        lbl1 = jnp.tile(jnp.arange(4, dtype=jnp.int32), 4)
        lbl2 = jnp.repeat(jnp.arange(4, dtype=jnp.int32), 4)

        with counter.expect(new_traces=1):
            out1 = compiled(emb1, lbl1)
        with counter.expect(new_traces=0):
            out2 = compiled(emb2, lbl2)
        assert _extract_valid_triplets(out1) == _extract_valid_triplets(miner.mine(emb1, lbl1))
        assert _extract_valid_triplets(out2) == _extract_valid_triplets(miner.mine(emb2, lbl2))

    def test_vmap_and_scan(self) -> None:
        miner = HardNegativeMiner()
        key = jax.random.key(19)
        batched_emb = jax.random.normal(key, (4, 10, 6))
        batched_lbl = jnp.broadcast_to(jnp.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 1]), (4, 10))

        vmapped = jax.jit(jax.vmap(miner.mine))(batched_emb, batched_lbl)
        assert vmapped.anchors.shape == (4, 100)
        assert vmapped.valid.shape == (4, 100)

        def step(
            carry: jax.Array, xs: tuple[jax.Array, jax.Array]
        ) -> tuple[jax.Array, MinedIndices]:
            emb, lbl = xs
            mined = miner.mine(emb, lbl)
            return carry + jnp.sum(mined.valid), mined

        total_valid, scanned = jax.jit(lambda e, y: jax.lax.scan(step, jnp.int32(0), (e, y)))(
            batched_emb, batched_lbl
        )
        assert scanned.anchors.shape == (4, 100)

        expected_total = 0
        for b in range(4):
            eager = miner.mine(batched_emb[b], batched_lbl[b])
            expected_total += int(jnp.sum(eager.valid))
            assert jnp.array_equal(vmapped.anchors[b], eager.anchors)
            assert jnp.array_equal(vmapped.positives[b], eager.positives)
            assert jnp.array_equal(vmapped.negatives[b], eager.negatives)
            assert jnp.array_equal(vmapped.valid[b], eager.valid)
            assert jnp.array_equal(scanned.valid[b], eager.valid)
            assert jnp.array_equal(scanned.negatives[b], eager.negatives)
        assert int(total_valid) == expected_total


class TestSemiHardMiner:
    """Tests for SemiHardMiner."""

    def test_returns_fixed_shape_mined_indices(self) -> None:
        miner = SemiHardMiner(margin=1.0)
        embeddings = jnp.array([[0.0, 0.0], [0.1, 0.0], [0.5, 0.0], [5.0, 0.0]])
        labels = jnp.array([0, 0, 1, 1])
        result = miner.mine(embeddings, labels)
        assert isinstance(result, MinedIndices)
        assert result.anchors.shape == (16,)
        assert result.positives.shape == (16,)
        assert result.negatives.shape == (16,)
        assert result.valid.shape == (16,)
        assert result.valid.dtype == jnp.bool_

    @pytest.mark.parametrize("n", [8, 32, 128, 135])
    @pytest.mark.parametrize("margin", [0.2, 1.0, 5.0])
    def test_matches_reference_random_batches(self, n: int, margin: float) -> None:
        miner = SemiHardMiner(margin=margin)
        key_emb, key_lbl = jax.random.split(jax.random.key(n + int(margin * 10)))
        embeddings = jax.random.normal(key_emb, (n, 16))
        labels = jax.random.randint(key_lbl, (n,), 0, 6)

        result = miner.mine(embeddings, labels)
        assert result.anchors.shape == (n * n,)
        assert result.valid.shape == (n * n,)
        expected = _reference_semi_hard_triplets(np.asarray(embeddings), np.asarray(labels), margin)
        assert _extract_valid_triplets(result) == expected

    def test_matches_reference_with_ties_and_boundaries(self) -> None:
        """Tests strict boundaries (d_ap < d_an < d_ap + margin) and lowest-index tie-breaking."""
        miner = SemiHardMiner(margin=1.0)
        # Anchor 0 at (0, 0), positive 1 at (1, 0) -> d_ap = 1.0, semi-hard window = (1.0, 2.0).
        # Neg 2 at (0, 1.0): d_an == d_ap (excluded)
        # Neg 3 at (0, 2.0): d_an == d_ap + margin (excluded)
        # Neg 4 at (0, 1.5) and Neg 5 at (0, -1.5): exact tie inside window -> pick index 4.
        # Neg 6 at (0, 1.75): farther inside window.
        embeddings = jnp.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 2.0],
                [0.0, 1.5],
                [0.0, -1.5],
                [0.0, 1.75],
            ]
        )
        labels = jnp.array([0, 0, 1, 1, 1, 1, 1])
        result = miner.mine(embeddings, labels)
        actual = _extract_valid_triplets(result)
        expected = _reference_semi_hard_triplets(
            np.asarray(embeddings), np.asarray(labels), margin=1.0
        )
        assert actual == expected
        assert (0, 1, 4) in actual

    def test_boundary_only_negatives_are_invalid(self) -> None:
        """Negatives with d_an == d_ap or d_an == d_ap + margin must not be selected."""
        miner = SemiHardMiner(margin=1.0)
        embeddings = jnp.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],  # d_an == d_ap == 1.0 from anchor 0
                [0.0, 2.0],  # d_an == d_ap + margin == 2.0 from anchor 0
            ]
        )
        labels = jnp.array([0, 0, 1, 1])
        result = miner.mine(embeddings, labels)
        actual = _extract_valid_triplets(result)
        expected = _reference_semi_hard_triplets(
            np.asarray(embeddings), np.asarray(labels), margin=1.0
        )
        assert actual == expected
        assert all(anchor != 0 for anchor, _, _ in actual)

    def test_single_class_returns_all_invalid(self) -> None:
        miner = SemiHardMiner(margin=1.0)
        embeddings = jnp.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        labels = jnp.array([0, 0, 0])
        result = miner.mine(embeddings, labels)
        assert result.anchors.shape == (9,)
        assert result.valid.shape == (9,)
        assert not bool(jnp.any(result.valid))

    def test_anchor_without_positive_excluded(self) -> None:
        miner = SemiHardMiner(margin=2.0)
        embeddings = jnp.array(
            [
                [0.0, 0.0],
                [0.5, 0.0],
                [1.0, 0.0],  # singleton class 1
                [1.5, 0.0],
                [2.0, 0.0],
            ]
        )
        labels = jnp.array([0, 0, 1, 2, 2])
        result = miner.mine(embeddings, labels)
        actual = _extract_valid_triplets(result)
        expected = _reference_semi_hard_triplets(
            np.asarray(embeddings), np.asarray(labels), margin=2.0
        )
        assert actual == expected
        assert all(anchor != 2 for anchor, _, _ in actual)

    def test_no_semi_hard_negatives_all_invalid(self) -> None:
        miner = SemiHardMiner(margin=0.5)
        embeddings = jnp.array([[0.0, 0.0], [0.1, 0.0], [10.0, 0.0], [10.1, 0.0]])
        labels = jnp.array([0, 0, 1, 1])
        result = miner.mine(embeddings, labels)
        assert result.anchors.shape == (16,)
        assert not bool(jnp.any(result.valid))

    def test_empty_and_singleton_batches(self) -> None:
        miner = SemiHardMiner(margin=1.0)
        empty_res = miner.mine(jnp.zeros((0, 4)), jnp.zeros((0,), dtype=jnp.int32))
        assert empty_res.anchors.shape == (0,)
        assert empty_res.valid.shape == (0,)

        single_res = miner.mine(jnp.zeros((1, 4)), jnp.array([0]))
        assert single_res.anchors.shape == (1,)
        assert not bool(jnp.any(single_res.valid))

    @pytest.mark.parametrize("scale", [1e-20, 1e20])
    def test_extreme_scale_invariance(self, scale: float) -> None:
        key_emb, key_lbl = jax.random.split(jax.random.key(23))
        embeddings = jax.random.normal(key_emb, (16, 8))
        labels = jax.random.randint(key_lbl, (16,), 0, 4)

        base = _extract_valid_triplets(SemiHardMiner(margin=1.0).mine(embeddings, labels))
        scaled = _extract_valid_triplets(
            SemiHardMiner(margin=1.0 * scale).mine(embeddings * scale, labels)
        )
        assert scaled == base

    def test_jit_single_trace(self) -> None:
        miner = SemiHardMiner(margin=1.0)
        counter = TraceCounter()
        compiled = jax.jit(counter.wrap(miner.mine))

        k1, k2 = jax.random.split(jax.random.key(29))
        emb1 = jax.random.normal(k1, (16, 8))
        emb2 = jax.random.normal(k2, (16, 8))
        lbl1 = jnp.tile(jnp.arange(4, dtype=jnp.int32), 4)
        lbl2 = jnp.repeat(jnp.arange(4, dtype=jnp.int32), 4)

        with counter.expect(new_traces=1):
            out1 = compiled(emb1, lbl1)
        with counter.expect(new_traces=0):
            out2 = compiled(emb2, lbl2)
        assert _extract_valid_triplets(out1) == _extract_valid_triplets(miner.mine(emb1, lbl1))
        assert _extract_valid_triplets(out2) == _extract_valid_triplets(miner.mine(emb2, lbl2))

    def test_vmap_and_scan(self) -> None:
        miner = SemiHardMiner(margin=1.5)
        batched_emb = jax.random.normal(jax.random.key(31), (4, 10, 6))
        batched_lbl = jnp.broadcast_to(jnp.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 1]), (4, 10))

        vmapped = jax.jit(jax.vmap(miner.mine))(batched_emb, batched_lbl)
        assert vmapped.anchors.shape == (4, 100)
        assert vmapped.valid.shape == (4, 100)

        def step(
            carry: jax.Array, xs: tuple[jax.Array, jax.Array]
        ) -> tuple[jax.Array, MinedIndices]:
            emb, lbl = xs
            mined = miner.mine(emb, lbl)
            return carry + jnp.sum(mined.valid), mined

        total_valid, scanned = jax.jit(lambda e, y: jax.lax.scan(step, jnp.int32(0), (e, y)))(
            batched_emb, batched_lbl
        )
        assert scanned.anchors.shape == (4, 100)

        expected_total = 0
        for b in range(4):
            eager = miner.mine(batched_emb[b], batched_lbl[b])
            expected_total += int(jnp.sum(eager.valid))
            assert jnp.array_equal(vmapped.anchors[b], eager.anchors)
            assert jnp.array_equal(vmapped.positives[b], eager.positives)
            assert jnp.array_equal(vmapped.negatives[b], eager.negatives)
            assert jnp.array_equal(vmapped.valid[b], eager.valid)
            assert jnp.array_equal(scanned.valid[b], eager.valid)
            assert jnp.array_equal(scanned.negatives[b], eager.negatives)
        assert int(total_valid) == expected_total
