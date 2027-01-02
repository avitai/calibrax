"""Text evaluation metrics -- n-gram and math based.

All metrics in this module are n-gram counting or mathematical operations.
No pretrained models, no transformers, no neural networks.

Includes: BLEU, ROUGE-N, ROUGE-L, perplexity, and distinct-n.
Registered with ``domain="text"``.

Note: BLEU/ROUGE/distinct_n operate on Python strings or token sequences
and are NOT JAX-traceable. Perplexity operates on JAX arrays.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Sequence

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from calibrax.metrics._utils import _promote_working_float, substitute_excluded


def _tokenize(text: str | Sequence[Hashable]) -> list[Hashable]:
    """Tokenize input by whitespace if string, or return as a list if already tokenized.

    Args:
        text: String to tokenize or pre-tokenized sequence.

    Returns:
        List of tokens.
    """
    if isinstance(text, str):
        return list[Hashable](text.split())
    return list(text)


def _get_ngrams(tokens: Sequence[Hashable], n: int) -> Counter[tuple[Hashable, ...]]:
    """Extract n-gram counts from a token sequence.

    Args:
        tokens: Sequence of tokens.
        n: N-gram order.

    Returns:
        Counter of n-gram tuples.
    """
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _modified_precision(
    cand_tokens: Sequence[Hashable],
    ref_token_lists: Sequence[Sequence[Hashable]],
    n: int,
) -> float | None:
    """Compute modified n-gram precision for a single n-gram order.

    Clips candidate n-gram counts by the maximum reference count for each n-gram.

    Args:
        cand_tokens: Tokenized candidate translation.
        ref_token_lists: Sequence of tokenized reference translations.
        n: N-gram order.

    Returns:
        Precision value in (0, 1], or None if candidate has no n-grams
        or precision is zero (caller should short-circuit to 0.0).
    """
    cand_ngrams = _get_ngrams(cand_tokens, n)
    if not cand_ngrams:
        return None

    clipped_count = 0
    total_count = 0
    for ngram, count in cand_ngrams.items():
        max_ref_count = max(
            _get_ngrams(ref_tokens, n).get(ngram, 0) for ref_tokens in ref_token_lists
        )
        clipped_count += min(count, max_ref_count)
        total_count += count

    if total_count == 0:
        return None
    precision = clipped_count / total_count
    if precision == 0:
        return None
    return precision


def bleu[RefT: str | Sequence[Hashable]](
    candidate: str | Sequence[Hashable],
    references: list[RefT],
    *,
    max_n: int = 4,
    weights: tuple[float, ...] | None = None,
) -> float:
    """BLEU score for machine translation evaluation.

    Computes modified n-gram precision for n=1..max_n with brevity penalty.

    Args:
        candidate: Candidate translation (string or token sequence).
        references: The reference translations, each a string or a token sequence. A list, not
            any sequence: a bare string would otherwise read as one reference per character.
        max_n: Maximum n-gram order (default 4 for BLEU-4).
        weights: Weights for each n-gram order. Default: uniform (1/max_n each).

    Returns:
        BLEU score in [0, 1]. 1.0 = perfect match.

    Examples:
        >>> bleu("the cat sat on the mat", ["the cat is on the mat"])
        ...
    """
    if weights is None:
        weights = tuple(1.0 / max_n for _ in range(max_n))

    cand_tokens = _tokenize(candidate)
    ref_token_lists = [_tokenize(ref) for ref in references]

    if not cand_tokens:
        return 0.0

    # Modified n-gram precisions
    log_precisions = 0.0
    for n in range(1, max_n + 1):
        precision = _modified_precision(cand_tokens, ref_token_lists, n)
        if precision is None:
            return 0.0
        log_precisions += weights[n - 1] * math.log(precision)

    # Brevity penalty
    cand_len = len(cand_tokens)
    ref_lens = [len(ref) for ref in ref_token_lists]
    closest_ref_len = min(ref_lens, key=lambda r: (abs(r - cand_len), r))
    bp = math.exp(min(0, 1 - closest_ref_len / cand_len)) if cand_len > 0 else 0.0

    return bp * math.exp(log_precisions)


def rouge_n(
    candidate: str | Sequence[Hashable],
    reference: str | Sequence[Hashable],
    *,
    n: int = 1,
) -> float:
    """ROUGE-N recall: fraction of reference n-grams found in candidate.

    Args:
        candidate: Candidate text (string or token sequence).
        reference: Reference text (string or token sequence).
        n: N-gram order (default 1 for ROUGE-1).

    Returns:
        ROUGE-N recall in [0, 1]. 1.0 = all reference n-grams found.

    Examples:
        >>> rouge_n("the cat sat on the mat", "the cat is on the mat", n=1)
        ...
    """
    cand_tokens = _tokenize(candidate)
    ref_tokens = _tokenize(reference)

    ref_ngrams = _get_ngrams(ref_tokens, n)
    cand_ngrams = _get_ngrams(cand_tokens, n)

    if not ref_ngrams:
        return 0.0

    overlap = 0
    for ngram, count in ref_ngrams.items():
        overlap += min(count, cand_ngrams.get(ngram, 0))

    return overlap / sum(ref_ngrams.values())


def rouge_l(
    candidate: str | Sequence[Hashable],
    reference: str | Sequence[Hashable],
) -> float:
    """ROUGE-L: longest common subsequence F1 score.

    Computes the harmonic mean ``2 * P * R / (P + R)`` (equivalently
    ``2 * lcs / (len(candidate) + len(reference))``) of LCS precision
    ``P = lcs / len(candidate)`` and recall ``R = lcs / len(reference)``
    (Lin 2004, *ROUGE: A Package for Automatic Evaluation of Summaries*).

    Lin (2004) leaves ``beta`` as a parameter in the general F-measure; this
    implementation fixes ``beta = 1`` (F1), matching the standard ROUGE-L F1
    definition used by Google Research ``rouge_score`` and ``torchmetrics``.
    Returns ``0.0`` when either input is empty or shares no common subsequence.

    Args:
        candidate: Candidate text (string or token sequence).
        reference: Reference text (string or token sequence).

    Returns:
        ROUGE-L F1 score in [0, 1]. 1.0 = identical sequences.

    Examples:
        >>> rouge_l("the cat sat on the mat", "the cat is on the mat")
        ...
    """
    cand_tokens = _tokenize(candidate)
    ref_tokens = _tokenize(reference)

    if not cand_tokens or not ref_tokens:
        return 0.0

    # LCS via dynamic programming
    m, n = len(cand_tokens), len(ref_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if cand_tokens[i - 1] == ref_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs_len = dp[m][n]

    if lcs_len == 0:
        return 0.0

    # F1 = 2 * precision * recall / (precision + recall) = 2 * lcs_len / (m + n).
    return (2 * lcs_len) / (m + n)


def perplexity(log_probabilities: ArrayLike, *, mask: ArrayLike | None = None) -> jax.Array:
    """Perplexity from log-probabilities.

    Computes ``exp(-mean(log_probs))`` over the scored positions. Lower is better.
    With a ``mask``, only positions whose mask is non-zero count, so padding and
    prompt tokens can be left out of the mean; a mask that keeps nothing has no
    tokens to score and the perplexity is infinite.

    Args:
        log_probabilities: Array of log-probabilities from a language model.
        mask: Optional weights with the same shape, non-zero where a position
            counts. Booleans and 0/1 floats are both accepted. A position the
            mask drops contributes nothing even if its log-probability is
            ``NaN`` or infinite.

    Returns:
        Perplexity value >= 1.0 as a JAX scalar.

    Raises:
        ValueError: If ``mask`` does not have the shape of ``log_probabilities``.

    Examples:
        >>> import jax.numpy as jnp
        >>> perplexity(jnp.array([0.0, 0.0, 0.0]))  # Perfect model
        1.0
        >>> perplexity(jnp.array([-1.0, -9.0]), mask=jnp.array([1, 0]))  # e
    """
    log_probs_raw = jnp.asarray(log_probabilities)
    if mask is None:
        (log_probs,) = _promote_working_float(log_probs_raw)
        return jnp.exp(-jnp.mean(log_probs))
    log_probs, weights = _promote_working_float(log_probs_raw, jnp.asarray(mask))
    if weights.shape != log_probs.shape:
        msg = f"mask shape {weights.shape} must match log_probabilities shape {log_probs.shape}"
        raise ValueError(msg)
    # This parameter is the weights as well as the mask, so a zero entry cannot be read as
    # an observation of weight zero: it is the only way a caller can drop a position.
    log_probs = substitute_excluded(log_probs, weights != 0.0)
    count = jnp.sum(weights)
    scored = jnp.sum(log_probs * weights)
    return jnp.where(count > 0, jnp.exp(-scored / jnp.maximum(count, 1.0)), jnp.inf)


def distinct_n(tokens: Sequence[Hashable], *, n: int = 1) -> float:
    """Distinct-N: ratio of unique n-grams to total n-grams.

    Measures lexical diversity. Higher = more diverse vocabulary usage.

    Args:
        tokens: Sequence of tokens.
        n: N-gram order (default 1 for unigram diversity).

    Returns:
        Distinct-N ratio in [0, 1]. 1.0 = all n-grams unique.

    Examples:
        >>> distinct_n(["the", "cat", "sat", "on"], n=1)
        1.0
        >>> distinct_n(["the", "the", "the"], n=1)
        0.333...
    """
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0
    return len(set(ngrams)) / len(ngrams)
