"""Tests for text evaluation metrics."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from fractions import Fraction
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from calibrax.core.models import MetricDirection
from calibrax.metrics import MetricRegistry
from calibrax.metrics.functional.text import (
    bleu,
    distinct_n,
    perplexity,
    rouge_l,
    rouge_n,
)


class TestBLEU:
    """Tests for bleu."""

    def test_identical_text(self) -> None:
        candidate = "the cat sat on the mat"
        references = ["the cat sat on the mat"]
        result = bleu(candidate, references)
        assert result == pytest.approx(1.0, abs=1e-4)

    def test_no_overlap(self) -> None:
        candidate = "hello world"
        references = ["foo bar baz qux"]
        result = bleu(candidate, references)
        assert result == pytest.approx(0.0, abs=1e-5)

    def test_brevity_penalty(self) -> None:
        candidate = "the cat"
        references = ["the cat sat on the mat"]
        result = bleu(candidate, references)
        assert result < 1.0  # Penalized for being too short

    def test_multiple_references(self) -> None:
        candidate = "the cat sat on the mat"
        references = ["the cat is on the mat", "there is a cat on the mat"]
        # Use max_n=2 since short sentences have 0 4-gram overlap
        result = bleu(candidate, references, max_n=2)
        assert 0.0 < result <= 1.0

    def test_pre_tokenized_input(self) -> None:
        candidate = ["the", "cat", "sat", "on", "the"]
        references = [["the", "cat", "sat", "on", "the"]]
        result = bleu(candidate, references)
        assert result == pytest.approx(1.0, abs=1e-4)

    def test_returns_float(self) -> None:
        result = bleu("hello", ["hello"])
        assert isinstance(result, float)

    def test_integer_token_sequences(self) -> None:
        cand_list = [1, 2, 3, 4, 5]
        ref_list = [1, 2, 3, 4, 5]
        str_score = bleu(
            [str(token) for token in cand_list],
            [[str(token) for token in ref_list]],
        )
        assert bleu(cand_list, [ref_list]) == pytest.approx(str_score, rel=1e-15, abs=0.0)
        assert bleu(tuple(cand_list), [tuple(ref_list)]) == pytest.approx(
            str_score, rel=1e-15, abs=0.0
        )

    @pytest.mark.parametrize(
        ("tokens", "max_n"),
        [
            (np.array([0]), 1),
            (np.array([1, 2, 3]), 1),
            (np.array([1, 2, 3]), 3),
        ],
    )
    def test_numpy_token_array_identical_is_one(
        self,
        tokens: np.ndarray,
        max_n: int,
    ) -> None:
        token_seq = cast(Sequence[Hashable], tokens)
        assert bleu(token_seq, [token_seq], max_n=max_n) == 1.0


class TestRougeN:
    """Tests for rouge_n."""

    def test_identical_text(self) -> None:
        text = "the cat sat on the mat"
        assert rouge_n(text, text, n=1) == pytest.approx(1.0, abs=1e-5)

    def test_no_overlap(self) -> None:
        assert rouge_n("hello world", "foo bar baz", n=1) == pytest.approx(0.0, abs=1e-5)

    def test_known_recall(self) -> None:
        # Reference: "the cat sat" (3 unigrams)
        # Candidate: "the cat ran" → 2/3 overlap
        result = rouge_n("the cat ran", "the cat sat", n=1)
        assert result == pytest.approx(2.0 / 3.0, abs=1e-5)

    def test_bigram(self) -> None:
        text = "the cat sat on the mat"
        assert rouge_n(text, text, n=2) == pytest.approx(1.0, abs=1e-5)

    def test_integer_token_sequences(self) -> None:
        cand_list = [1, 2, 9]
        ref_list = [1, 2, 3]
        str_score = rouge_n(
            [str(token) for token in cand_list],
            [str(token) for token in ref_list],
            n=1,
        )
        assert rouge_n(cand_list, ref_list, n=1) == pytest.approx(str_score, rel=1e-15, abs=0.0)
        assert rouge_n(tuple(cand_list), tuple(ref_list), n=1) == pytest.approx(
            float(Fraction(2, 3)), rel=1e-15, abs=0.0
        )


class TestRougeL:
    """Tests for rouge_l."""

    def test_identical_text(self) -> None:
        text = "the cat sat on the mat"
        assert rouge_l(text, text) == pytest.approx(1.0, abs=1e-4)

    def test_no_overlap(self) -> None:
        assert rouge_l("hello world", "foo bar baz") == pytest.approx(0.0, abs=1e-5)

    def test_known_lcs(self) -> None:
        # LCS of "a b c d" and "a c d e" is "a c d" (length 3)
        result = rouge_l("a b c d", "a c d e")
        assert result > 0.0

    @pytest.mark.parametrize(
        ("candidate", "reference", "lcs_len"),
        [
            # precision = 1/1 = 1.00, recall = 1/10 = 0.10 -> F1 = 2/11
            (["a"], ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"], 1),
            # precision = 1/2 = 0.50, recall = 1/4 = 0.25 -> F1 = 1/3
            (["a", "x"], ["a", "b", "c", "d"], 1),
        ],
    )
    def test_f1_asymmetric_precision_and_recall(
        self,
        candidate: list[str],
        reference: list[str],
        lcs_len: int,
    ) -> None:
        precision = Fraction(lcs_len, len(candidate))
        recall = Fraction(lcs_len, len(reference))
        expected = float(2 * precision * recall / (precision + recall))
        assert rouge_l(candidate, reference) == pytest.approx(expected, rel=1e-15, abs=0.0)

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            (["a"], ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]),
            (["a", "x"], ["a", "b", "c", "d"]),
            ("the quick fox", "the quick brown fox jumps over a lazy dog"),
        ],
    )
    def test_symmetry(self, first: str | list[str], second: str | list[str]) -> None:
        assert rouge_l(first, second) == rouge_l(second, first)

    def test_no_common_subsequence_is_exact_zero(self) -> None:
        assert rouge_l("hello world", "foo bar baz") == 0.0
        assert rouge_l(["a", "b"], ["c", "d", "e"]) == 0.0
        assert rouge_l([], ["a"]) == 0.0
        assert rouge_l(["a"], []) == 0.0

    def test_integer_token_sequences(self) -> None:
        cand_list = [1, 2, 3, 4]
        ref_list = [1, 3, 4, 5, 6]
        expected = float(Fraction(2 * 3, len(cand_list) + len(ref_list)))
        assert rouge_l(cand_list, ref_list) == pytest.approx(expected, rel=1e-15, abs=0.0)
        assert rouge_l(tuple(cand_list), tuple(ref_list)) == rouge_l(
            [str(token) for token in cand_list],
            [str(token) for token in ref_list],
        )

    @pytest.mark.parametrize(
        "tokens",
        [
            np.array([0]),
            np.array([1, 2, 3]),
        ],
    )
    def test_numpy_token_array_identical_is_one(self, tokens: np.ndarray) -> None:
        token_seq = cast(Sequence[Hashable], tokens)
        assert rouge_l(token_seq, token_seq) == 1.0


class TestPerplexity:
    """Tests for perplexity."""

    def test_perfect_model(self) -> None:
        log_probs = jnp.array([0.0, 0.0, 0.0])
        assert perplexity(log_probs) == pytest.approx(1.0, abs=1e-5)

    def test_known_value(self) -> None:
        # exp(-mean([-1, -1])) = exp(1) ≈ 2.718
        log_probs = jnp.array([-1.0, -1.0])
        assert perplexity(log_probs) == pytest.approx(math.e, abs=1e-4)

    def test_higher_entropy(self) -> None:
        low_entropy = perplexity(jnp.array([-0.1, -0.1]))
        high_entropy = perplexity(jnp.array([-2.0, -2.0]))
        assert high_entropy > low_entropy

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array."""
        result = perplexity(jnp.array([-1.0]))
        assert isinstance(result, jax.Array)


class TestMaskedPerplexity:
    """Tests for perplexity over a token mask."""

    def test_mask_selects_the_scored_positions(self) -> None:
        log_probs = jnp.array([[-1.0, -2.0, -9.0], [-0.5, -9.0, -9.0]])
        mask = jnp.array([[1, 1, 0], [1, 0, 0]])
        expected = perplexity(jnp.array([-1.0, -2.0, -0.5]))
        assert perplexity(log_probs, mask=mask) == pytest.approx(float(expected), abs=1e-5)

    def test_full_mask_equals_no_mask(self) -> None:
        log_probs = jnp.array([-0.3, -1.7, -2.2])
        assert perplexity(log_probs, mask=jnp.ones(3)) == pytest.approx(
            float(perplexity(log_probs)), abs=1e-6
        )

    def test_boolean_mask_is_accepted(self) -> None:
        log_probs = jnp.array([-1.0, -3.0])
        assert perplexity(log_probs, mask=jnp.array([True, False])) == pytest.approx(
            math.e, abs=1e-5
        )

    def test_empty_mask_is_infinite(self) -> None:
        assert perplexity(jnp.array([-1.0, -2.0]), mask=jnp.zeros(2)) == jnp.inf

    def test_mask_shape_must_match(self) -> None:
        with pytest.raises(ValueError, match="mask"):
            perplexity(jnp.array([-1.0, -2.0]), mask=jnp.ones(3))

    def test_jit_compatible(self) -> None:
        scored = jax.jit(perplexity)
        log_probs = jnp.array([-1.0, -2.0, -9.0])
        mask = jnp.array([1.0, 1.0, 0.0])
        assert scored(log_probs, mask=mask) == pytest.approx(
            float(perplexity(log_probs, mask=mask)), abs=1e-5
        )


class TestDistinctN:
    """Tests for distinct_n."""

    def test_all_unique(self) -> None:
        tokens = ["the", "cat", "sat", "on"]
        assert distinct_n(tokens, n=1) == pytest.approx(1.0, abs=1e-5)

    def test_all_same(self) -> None:
        tokens = ["the", "the", "the"]
        assert distinct_n(tokens, n=1) == pytest.approx(1.0 / 3.0, abs=1e-5)

    def test_bigram_diversity(self) -> None:
        tokens = ["a", "b", "a", "b"]  # bigrams: (a,b), (b,a), (a,b) → 2/3 unique
        assert distinct_n(tokens, n=2) == pytest.approx(2.0 / 3.0, abs=1e-5)

    def test_integer_token_sequences(self) -> None:
        tokens_list = [1, 2, 1, 2]
        str_score = distinct_n([str(token) for token in tokens_list], n=2)
        assert distinct_n(tokens_list, n=2) == pytest.approx(str_score, rel=1e-15, abs=0.0)
        assert distinct_n(tuple(tokens_list), n=2) == pytest.approx(
            float(Fraction(2, 3)), rel=1e-15, abs=0.0
        )


class TestTextMetricRegistration:
    """Tests for text metric registration."""

    def test_all_registered(self) -> None:
        registry = MetricRegistry()
        expected = ["bleu", "rouge_n", "rouge_l", "perplexity", "distinct_n"]
        for name in expected:
            assert registry.has(name), f"Metric '{name}' not registered"

    def test_text_domain(self) -> None:
        registry = MetricRegistry()
        text_metrics = registry.list_by_domain("text")
        assert len(text_metrics) == 5

    def test_perplexity_direction_lower(self) -> None:
        registry = MetricRegistry()
        assert registry.get("perplexity").direction == MetricDirection.LOWER
