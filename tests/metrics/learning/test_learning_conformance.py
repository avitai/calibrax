"""Accuracy, precision, edge-case, and transform conformance tests for learning losses."""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import (
    assert_forward_error,
    forward_error_ratio,
    mixed_condition_number,
)

from calibrax.metrics.learning._base import (
    _DISTANCE_CHUNK_SIZE,
    _pairwise_distances,
    MetricLearningLoss,
)
from calibrax.metrics.learning.angular import ArcFaceLoss, CosFaceLoss
from calibrax.metrics.learning.contrastive import (
    ContrastiveLoss,
    NTXentLoss,
    TripletMarginLoss,
)
from calibrax.metrics.learning.proxy import ProxyAnchorLoss, ProxyNCALoss
from tests.metrics.test_registry_conformance import _non_highest_products


type _NNXLoss = ArcFaceLoss | CosFaceLoss | ProxyNCALoss | ProxyAnchorLoss
type _LearningLoss = MetricLearningLoss | _NNXLoss


# ---------------------------------------------------------------------------
# Independent float64 mathematical reference implementations
# ---------------------------------------------------------------------------


def _ref_normalize(x: jax.Array, *, axis: int = -1) -> jax.Array:
    """Exact float64 L2 unit normalization without overflow on extreme scales."""
    scale = jnp.max(jnp.abs(x), axis=axis, keepdims=True)
    safe_scale = jnp.where(scale > 0.0, scale, 1.0)
    xs = x / safe_scale
    norm = jnp.sqrt(jnp.sum(xs * xs, axis=axis, keepdims=True))
    return jnp.where(scale > 0.0, xs / jnp.where(norm > 0.0, norm, 1.0), 0.0)


def _ref_pairwise_distances_xy(a: jax.Array, b: jax.Array, *, self_batch: bool) -> jax.Array:
    """Exact float64 pairwise Euclidean distances between ``a`` and ``b``."""
    diff = a[:, None, :] - b[None, :, :]
    max_abs = jnp.max(jnp.abs(diff), axis=-1, keepdims=True)
    nonzero = max_abs[..., 0] > 0.0
    if self_batch:
        nonzero = nonzero & ~jnp.eye(a.shape[0], dtype=bool)
    safe_s = jnp.where(max_abs > 0.0, max_abs, 1.0)
    scaled = jnp.where(nonzero[:, :, None], diff / safe_s, 0.0)
    sq = jnp.sum(scaled * scaled, axis=-1)
    return jnp.where(nonzero, jnp.sqrt(jnp.where(nonzero, sq, 1.0)) * safe_s[..., 0], 0.0)


def _ref_pairwise_distances(embeddings: jax.Array) -> jax.Array:
    """Exact float64 pairwise Euclidean distances with safe zero diagonal."""
    n = embeddings.shape[0]
    diff = embeddings[:, None, :] - embeddings[None, :, :]
    off_diag = ~jnp.eye(n, dtype=bool)
    max_abs = jnp.max(jnp.abs(diff), axis=-1, keepdims=True)
    nonzero = off_diag & (max_abs[..., 0] > 0.0)
    safe_scale = jnp.where(max_abs > 0.0, max_abs, 1.0)
    scaled = jnp.where(nonzero[:, :, None], diff / safe_scale, 0.0)
    sq = jnp.sum(scaled * scaled, axis=-1)
    safe_sq = jnp.where(nonzero, sq, 1.0)
    return jnp.where(nonzero, jnp.sqrt(safe_sq) * safe_scale[..., 0], 0.0)


def _ref_contrastive(
    embeddings: jax.Array,
    labels: jax.Array,
    margin: float,
    *,
    reduction: str = "mean",
) -> jax.Array:
    """Direct float64 loop over unique unordered pairs (i < j)."""
    n = embeddings.shape[0]
    labels_np = np.asarray(labels)
    total = jnp.zeros((), dtype=embeddings.dtype)
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            diff = embeddings[i] - embeddings[j]
            scale = jnp.max(jnp.abs(diff))
            safe_scale = jnp.where(scale > 0.0, scale, 1.0)
            scaled = diff / safe_scale
            sq = jnp.sum(scaled * scaled)
            nonzero = sq > 0.0
            dist = jnp.where(nonzero, jnp.sqrt(jnp.where(nonzero, sq, 1.0)) * safe_scale, 0.0)
            if int(labels_np[i]) == int(labels_np[j]):
                total = total + dist * dist
            else:
                gap = jnp.maximum(margin - dist, 0.0)
                total = total + gap * gap
            count += 1
    if count == 0:
        return total
    return total if reduction == "sum" else total / count


def _ref_triplet(
    embeddings: jax.Array,
    labels: jax.Array,
    margin: float,
    *,
    reduction: str = "mean",
) -> jax.Array:
    """Direct float64 loop over all valid (anchor, positive, negative) triplets."""
    distances = _ref_pairwise_distances(embeddings)
    n = embeddings.shape[0]
    labels_np = np.asarray(labels)
    total = jnp.zeros((), dtype=embeddings.dtype)
    count = 0
    for a in range(n):
        for p in range(n):
            if p == a or int(labels_np[p]) != int(labels_np[a]):
                continue
            for neg in range(n):
                if int(labels_np[neg]) == int(labels_np[a]):
                    continue
                total = total + jnp.maximum(distances[a, p] - distances[a, neg] + margin, 0.0)
                count += 1
    if count == 0:
        return total
    return total if reduction == "sum" else total / count


def _ref_ntxent(
    embeddings: jax.Array,
    labels: jax.Array,
    temperature: float,
    *,
    reduction: str = "mean",
) -> jax.Array:
    n = embeddings.shape[0]
    if n <= 1:
        return jnp.zeros((), dtype=embeddings.dtype)
    en = _ref_normalize(embeddings, axis=-1)
    sim = (en @ en.T) / temperature
    not_self = ~jnp.eye(n, dtype=bool)
    pos_mask = (labels[:, None] == labels[None, :]) & not_self
    has_pos = jnp.any(pos_mask, axis=1)
    log_denom = jax.nn.logsumexp(sim, axis=1, where=not_self)
    pos_count = jnp.sum(pos_mask, axis=1)
    safe_pos_count = jnp.where(has_pos, pos_count, 1.0)
    log_num = jnp.sum(jnp.where(pos_mask, sim, 0.0), axis=1) / safe_pos_count
    per_anchor = jnp.where(has_pos, log_denom - log_num, 0.0)
    if reduction == "sum":
        return jnp.sum(per_anchor)
    num_valid = jnp.sum(has_pos)
    return jnp.where(num_valid > 0, jnp.sum(per_anchor) / jnp.maximum(num_valid, 1.0), 0.0)


def _ref_arcface(
    embeddings: jax.Array,
    weight: jax.Array,
    labels: jax.Array,
    margin: float,
    scale: float,
) -> jax.Array:
    en = _ref_normalize(embeddings, axis=-1)
    wn = _ref_normalize(weight, axis=0)
    cos_theta = en @ wn
    target_w = wn.T[labels]
    diff = en - target_w
    summ = en + target_w
    norm_diff = jnp.sqrt(jnp.sum(diff * diff, axis=-1))
    norm_sum = jnp.sqrt(jnp.sum(summ * summ, axis=-1))
    theta_target = 2.0 * jnp.arctan2(norm_diff, norm_sum)
    target_cos = jnp.cos(theta_target + margin)
    is_target = labels[:, None] == jnp.arange(cos_theta.shape[-1])[None, :]
    target_logits = jnp.where(is_target, target_cos[:, None], cos_theta)
    logits = target_logits * scale
    one_hot = jax.nn.one_hot(labels, cos_theta.shape[-1], dtype=logits.dtype)
    return jnp.mean(-jnp.sum(one_hot * jax.nn.log_softmax(logits, axis=-1), axis=-1))


def _ref_cosface(
    embeddings: jax.Array,
    weight: jax.Array,
    labels: jax.Array,
    margin: float,
    scale: float,
) -> jax.Array:
    en = _ref_normalize(embeddings, axis=-1)
    wn = _ref_normalize(weight, axis=0)
    cos_theta = en @ wn
    one_hot = jax.nn.one_hot(labels, cos_theta.shape[-1], dtype=cos_theta.dtype)
    logits = (cos_theta - margin * one_hot) * scale
    return jnp.mean(-jnp.sum(one_hot * jax.nn.log_softmax(logits, axis=-1), axis=-1))


def _ref_proxynca(
    embeddings: jax.Array,
    proxies: jax.Array,
    labels: jax.Array,
) -> jax.Array:
    en = _ref_normalize(embeddings, axis=-1)
    pn = _ref_normalize(proxies, axis=-1)
    diff = en[:, None, :] - pn[None, :, :]
    sq = jnp.sum(diff * diff, axis=-1)
    nonzero = sq > 0.0
    distances = jnp.where(nonzero, jnp.sqrt(jnp.where(nonzero, sq, 1.0)), 0.0)
    log_probs = jax.nn.log_softmax(-distances, axis=-1)
    one_hot = jax.nn.one_hot(labels, proxies.shape[0], dtype=log_probs.dtype)
    return jnp.mean(-jnp.sum(one_hot * log_probs, axis=-1))


def _ref_log1p_sum_exp(terms: list[jax.Array], dtype: jnp.dtype) -> jax.Array:
    """Compute ``log(1 + sum(exp(t)))`` directly in float64 without softplus or logsumexp."""
    if not terms:
        return jnp.zeros((), dtype=dtype)
    stacked = jnp.stack(terms)
    max_term = jax.lax.stop_gradient(jnp.max(stacked))
    shift = jax.lax.stop_gradient(jnp.maximum(max_term, jnp.zeros((), dtype=dtype)))
    shifted_sum = sum((jnp.exp(t - shift) for t in terms), jnp.zeros((), dtype=dtype))
    return jnp.where(
        max_term <= 0.0,
        jnp.log1p(shifted_sum),
        shift + jnp.log(jnp.exp(-shift) + shifted_sum),
    )


def _ref_proxy_anchor(
    embeddings: jax.Array,
    proxies: jax.Array,
    labels: jax.Array,
    margin: float,
    scale: float,
) -> jax.Array:
    """Direct float64 loop over proxies and samples (independent of softplus/logsumexp)."""
    num_classes = proxies.shape[0]
    batch_size = embeddings.shape[0]
    labels_np = np.asarray(labels)
    en = _ref_normalize(embeddings, axis=-1)
    pn = _ref_normalize(proxies, axis=-1)
    sim = pn @ en.T

    total = jnp.zeros((), dtype=embeddings.dtype)
    active_classes = 0
    for c in range(num_classes):
        pos_terms: list[jax.Array] = []
        neg_terms: list[jax.Array] = []
        for i in range(batch_size):
            if int(labels_np[i]) == c:
                pos_terms.append(-scale * (sim[c, i] - margin))
            else:
                neg_terms.append(scale * (sim[c, i] + margin))
        if not pos_terms:
            continue
        total = total + _ref_log1p_sum_exp(pos_terms, embeddings.dtype)
        total = total + _ref_log1p_sum_exp(neg_terms, embeddings.dtype)
        active_classes += 1
    if active_classes == 0:
        return total
    return total / active_classes


def _sample_batch(
    seed: int = 179,
    batch_size: int = 12,
    dim: int = 16,
    num_classes: int = 4,
) -> tuple[jax.Array, jax.Array]:
    rng = np.random.default_rng(seed)
    embeddings = jnp.asarray(rng.standard_normal((batch_size, dim)).astype(np.float32))
    labels = jnp.asarray(np.arange(batch_size) % num_classes, dtype=jnp.int32)
    return embeddings, labels


def _compute_ref_and_conditions(
    fn_ref_f64: Callable[..., jax.Array],
    *args_f32: jax.Array,
) -> tuple[jax.Array, tuple[jax.Array, ...], float, list[float]]:
    """Compute float64 reference value, gradients, and mixed condition numbers once."""
    argnums = tuple(range(len(args_f32)))
    with jax.enable_x64(True):
        args64 = tuple(a.astype(jnp.float64) for a in args_f32)
        val64, grads64 = jax.value_and_grad(fn_ref_f64, argnums=argnums)(*args64)
        cond_val = float(mixed_condition_number(fn_ref_f64, *args64))
        cond_grads = [
            float(
                mixed_condition_number(
                    lambda *xs, idx=i: jax.grad(fn_ref_f64, argnums=idx)(*xs),
                    *args64,
                )
            )
            for i in argnums
        ]
    return val64, grads64, cond_val, cond_grads


def _assert_matches_ref(
    val32: jax.Array,
    grads32: tuple[jax.Array, ...],
    ref: tuple[jax.Array, tuple[jax.Array, ...], float, list[float]],
    *,
    what: str,
) -> None:
    """Assert float32 value and gradients match a precomputed float64 reference."""
    val64, grads64, cond_val, cond_grads = ref
    assert_forward_error(val32, val64, condition=cond_val, what=f"{what} value")
    for idx, (g32, g64, cond_g) in enumerate(zip(grads32, grads64, cond_grads, strict=True)):
        assert_forward_error(g32, g64, condition=cond_g, what=f"{what} grad[{idx}]")


def _assert_val_and_grad_match(
    fn_f32: Callable[..., jax.Array],
    fn_ref_f64: Callable[..., jax.Array],
    *args_f32: jax.Array,
    what: str,
) -> None:
    """Verify float32 value and gradients against float64 reference via LAPACK dget04."""
    argnums = tuple(range(len(args_f32)))
    val32, grads32 = jax.value_and_grad(fn_f32, argnums=argnums)(*args_f32)
    ref = _compute_ref_and_conditions(fn_ref_f64, *args_f32)
    _assert_matches_ref(val32, grads32, ref, what=what)


# ---------------------------------------------------------------------------
# 1. Accuracy against float64 across temperatures, scales, and embedding scales
# ---------------------------------------------------------------------------


class TestFloat64Accuracy:
    """Value and gradient of every learning loss against a float64 reference."""

    @pytest.mark.parametrize("temperature", [0.5, 0.07, 0.05, 0.03, 0.01])
    @pytest.mark.parametrize("emb_scale", [1e-6, 1.0, 1e18])
    def test_ntxent_temperature_and_scale(self, temperature: float, emb_scale: float) -> None:
        emb, labels = _sample_batch(seed=10, batch_size=16, dim=16, num_classes=4)
        emb_s = emb * jnp.float32(emb_scale)
        loss_fn = NTXentLoss(temperature=temperature)
        _assert_val_and_grad_match(
            lambda e: loss_fn(e, labels),
            lambda e: _ref_ntxent(e, labels, temperature),
            emb_s,
            what=f"NTXentLoss(t={temperature}, scale={emb_scale:g})",
        )

    @pytest.mark.parametrize("scale", [32.0, 80.0, 100.0, 1000.0])
    @pytest.mark.parametrize("emb_scale", [1e-6, 1.0, 1e18])
    def test_proxy_anchor_scale_and_embedding_scale(
        self,
        scale: float,
        emb_scale: float,
    ) -> None:
        emb, labels = _sample_batch(seed=11, batch_size=12, dim=16, num_classes=4)
        loss_fn = ProxyAnchorLoss(
            num_classes=4, embedding_dim=16, margin=0.1, scale=scale, rngs=nnx.Rngs(11)
        )
        proxies = loss_fn._proxies[...]
        emb_s = emb * jnp.float32(emb_scale)
        graphdef, base_state = nnx.split(loss_fn)

        def call_f32(e: jax.Array, p: jax.Array) -> jax.Array:
            state = jax.tree.map(lambda _: p, base_state)
            return nnx.merge(graphdef, state)(e, labels)

        _assert_val_and_grad_match(
            call_f32,
            lambda e, p: _ref_proxy_anchor(e, p, labels, margin=0.1, scale=scale),
            emb_s,
            proxies,
            what=f"ProxyAnchorLoss(scale={scale}, emb={emb_scale:g})",
        )

    @pytest.mark.parametrize("scale", [80.0, 100.0, 1000.0])
    def test_proxy_anchor_opposite_to_proxies_no_overflow(self, scale: float) -> None:
        """Embeddings opposite to their own class proxies must stay finite up to scale=1000."""
        loss_fn = ProxyAnchorLoss(
            num_classes=4, embedding_dim=16, margin=0.1, scale=scale, rngs=nnx.Rngs(12)
        )
        proxies = loss_fn._proxies[...]
        labels = jnp.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=jnp.int32)
        rng = np.random.default_rng(12)
        perturb = jnp.asarray(rng.standard_normal((8, 16)).astype(np.float32)) * jnp.float32(1e-3)
        opposite_emb = -proxies[labels] + perturb
        graphdef, base_state = nnx.split(loss_fn)

        def call_f32(e: jax.Array, p: jax.Array) -> jax.Array:
            state = jax.tree.map(lambda _: p, base_state)
            return nnx.merge(graphdef, state)(e, labels)

        _assert_val_and_grad_match(
            call_f32,
            lambda e, p: _ref_proxy_anchor(e, p, labels, margin=0.1, scale=scale),
            opposite_emb,
            proxies,
            what=f"ProxyAnchorLoss opposite(scale={scale})",
        )

    @pytest.mark.parametrize("scale", [64.0, 1000.0])
    @pytest.mark.parametrize("emb_scale", [1e-6, 1.0, 1e18])
    def test_arcface_and_cosface_accuracy(self, scale: float, emb_scale: float) -> None:
        emb, labels = _sample_batch(seed=13, batch_size=12, dim=16, num_classes=4)
        emb_s = emb * jnp.float32(emb_scale)

        arc = ArcFaceLoss(
            num_classes=4, embedding_dim=16, margin=0.5, scale=scale, rngs=nnx.Rngs(13)
        )
        arc_w = arc._weight[...]
        arc_def, arc_base = nnx.split(arc)

        def arc_f32(e: jax.Array, w: jax.Array) -> jax.Array:
            state = jax.tree.map(lambda _: w, arc_base)
            return nnx.merge(arc_def, state)(e, labels)

        _assert_val_and_grad_match(
            arc_f32,
            lambda e, w: _ref_arcface(e, w, labels, margin=0.5, scale=scale),
            emb_s,
            arc_w,
            what=f"ArcFaceLoss(scale={scale}, emb={emb_scale:g})",
        )

        cos = CosFaceLoss(
            num_classes=4, embedding_dim=16, margin=0.35, scale=scale, rngs=nnx.Rngs(14)
        )
        cos_w = cos._weight[...]
        cos_def, cos_base = nnx.split(cos)

        def cos_f32(e: jax.Array, w: jax.Array) -> jax.Array:
            state = jax.tree.map(lambda _: w, cos_base)
            return nnx.merge(cos_def, state)(e, labels)

        _assert_val_and_grad_match(
            cos_f32,
            lambda e, w: _ref_cosface(e, w, labels, margin=0.35, scale=scale),
            emb_s,
            cos_w,
            what=f"CosFaceLoss(scale={scale}, emb={emb_scale:g})",
        )

    @pytest.mark.parametrize("emb_scale", [1e-6, 1.0, 1e18])
    def test_proxynca_accuracy_and_coincident_proxy(self, emb_scale: float) -> None:
        emb, labels = _sample_batch(seed=15, batch_size=12, dim=16, num_classes=4)
        emb_s = emb * jnp.float32(emb_scale)
        pnca = ProxyNCALoss(num_classes=4, embedding_dim=16, rngs=nnx.Rngs(15))
        proxies = pnca._proxies[...]
        pnca_def, pnca_base = nnx.split(pnca)

        def pnca_f32(e: jax.Array, p: jax.Array) -> jax.Array:
            state = jax.tree.map(lambda _: p, pnca_base)
            return nnx.merge(pnca_def, state)(e, labels)

        _assert_val_and_grad_match(
            pnca_f32,
            lambda e, p: _ref_proxynca(e, p, labels),
            emb_s,
            proxies,
            what=f"ProxyNCALoss(emb={emb_scale:g})",
        )

    def test_proxynca_coincident_embedding_has_no_epsilon_floor(self) -> None:
        """When embeddings match orthogonal unit proxies, value and gradient match closed form."""
        pnca = ProxyNCALoss(num_classes=3, embedding_dim=3, rngs=nnx.Rngs(16))
        pnca._proxies[...] = jnp.eye(3, dtype=jnp.float32)
        labels = jnp.array([0, 1, 2], dtype=jnp.int32)
        emb = jnp.eye(3, dtype=jnp.float32)
        val32, grad32 = jax.value_and_grad(lambda e: pnca(e, labels))(emb)

        exp_neg_sqrt2 = math.exp(-math.sqrt(2.0))
        expected_val = np.float64(math.log(1.0 + 2.0 * exp_neg_sqrt2))
        q_off = exp_neg_sqrt2 / (1.0 + 2.0 * exp_neg_sqrt2)
        expected_grad = (q_off / (3.0 * math.sqrt(2.0))) * (np.ones((3, 3)) - np.eye(3))

        assert_forward_error(val32, expected_val, condition=2.0, what="ProxyNCALoss coincident val")
        assert_forward_error(
            grad32, expected_grad, condition=4.0, what="ProxyNCALoss coincident grad"
        )

    @pytest.mark.parametrize("emb_scale", [1e-6, 1e-4, 1.0, 1e18])
    def test_contrastive_embedding_scales(self, emb_scale: float) -> None:
        emb, labels = _sample_batch(seed=17, batch_size=12, dim=16, num_classes=4)
        emb_s = emb * jnp.float32(emb_scale)
        # Scale margin with embeddings so both positive and negative terms are active.
        margin = 5.0 * emb_scale
        loss_fn = ContrastiveLoss(margin=margin)
        _assert_val_and_grad_match(
            lambda e: loss_fn(e, labels),
            lambda e: _ref_contrastive(e, labels, margin),
            emb_s,
            what=f"ContrastiveLoss(emb={emb_scale:g})",
        )

    def test_contrastive_coincident_positive_pair_zero_loss_and_grad(self) -> None:
        emb = jnp.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=jnp.float32)
        labels = jnp.array([0, 0], dtype=jnp.int32)
        val, grad = jax.value_and_grad(lambda e: ContrastiveLoss(margin=1.0)(e, labels))(emb)
        assert float(val) == 0.0
        assert bool(jnp.all(grad == 0.0))

    @pytest.mark.parametrize("emb_scale", [1e-6, 1e-4, 1.0, 1e18, 1e20])
    def test_triplet_embedding_scales(self, emb_scale: float) -> None:
        emb, labels = _sample_batch(seed=18, batch_size=12, dim=16, num_classes=4)
        emb_s = emb * jnp.float32(emb_scale)
        margin = 2.0 * emb_scale
        loss_fn = TripletMarginLoss(margin=margin)
        _assert_val_and_grad_match(
            lambda e: loss_fn(e, labels),
            lambda e: _ref_triplet(e, labels, margin),
            emb_s,
            what=f"TripletMarginLoss(emb={emb_scale:g})",
        )

    def test_triplet_coincident_anchor_positive_zero_ap_gradient(self) -> None:
        """Coincident anchor and positive have distance 0 and exact expected gradient."""
        emb = jnp.array([[0.0, 0.0], [0.0, 0.0], [0.5, 0.0]], dtype=jnp.float32)
        labels = jnp.array([0, 0, 1], dtype=jnp.int32)
        loss_fn = TripletMarginLoss(margin=1.0)
        val, grad = jax.value_and_grad(lambda e: loss_fn(e, labels))(emb)
        # d(a, p) = 0 (grad 0), d(a, n) = 0.5 -> loss = 0.5, exact analytic gradient below.
        expected_grad = np.array([[0.5, 0.0], [0.5, 0.0], [-1.0, 0.0]], dtype=np.float64)
        assert_forward_error(val, np.float64(0.5), condition=2.0, what="Triplet coincident value")
        assert_forward_error(grad, expected_grad, condition=2.0, what="Triplet coincident grad")

    @pytest.mark.parametrize("angle", [1e-2, 1e-3, 3e-4, 1e-4])
    def test_arcface_gradient_near_class_centre(self, angle: float) -> None:
        """ArcFace embedding gradient stays accurate when embeddings approach class centres."""
        rng = np.random.default_rng(42)
        num_classes, dim, batch = 8, 128, 16
        w64 = rng.standard_normal((dim, num_classes))
        w64 /= np.linalg.norm(w64, axis=0, keepdims=True)
        w32 = jnp.asarray(w64.astype(np.float32))
        labels = jnp.asarray(np.arange(batch) % num_classes, dtype=jnp.int32)

        t_true = w64[:, np.asarray(labels)].T
        perp = rng.standard_normal((batch, dim))
        perp = perp - np.sum(perp * t_true, axis=-1, keepdims=True) * t_true
        perp /= np.linalg.norm(perp, axis=-1, keepdims=True)
        emb32 = jnp.asarray((np.cos(angle) * t_true + np.sin(angle) * perp).astype(np.float32))

        arc = ArcFaceLoss(
            num_classes=num_classes, embedding_dim=dim, margin=0.5, scale=8.0, rngs=nnx.Rngs(42)
        )
        arc._weight[...] = w32
        val32, grad32 = jax.value_and_grad(lambda e: arc(e, labels))(emb32)
        with jax.enable_x64(True):
            e64, w64_j = emb32.astype(jnp.float64), w32.astype(jnp.float64)
            val64, grad64 = jax.value_and_grad(
                lambda e: _ref_arcface(e, w64_j, labels, margin=0.5, scale=8.0)
            )(e64)
            cond_val = float(
                mixed_condition_number(
                    lambda e: _ref_arcface(e, w64_j, labels, margin=0.5, scale=8.0), e64
                )
            )
            cond_grad = float(
                mixed_condition_number(
                    jax.grad(lambda x: _ref_arcface(x, w64_j, labels, margin=0.5, scale=8.0)),
                    e64,
                )
            )
        assert_forward_error(val32, val64, condition=cond_val, what=f"ArcFace angle={angle} val")
        assert_forward_error(
            grad32, grad64, condition=cond_grad, what=f"ArcFace angle={angle} grad"
        )

    @pytest.mark.parametrize("angle", [0.0, math.pi])
    def test_arcface_exact_zero_and_pi_angles_finite(self, angle: float) -> None:
        """Embeddings equal or opposite to their class centre produce finite gradients."""
        rng = np.random.default_rng(43)
        num_classes, dim, batch = 8, 32, 8
        w64 = rng.standard_normal((dim, num_classes))
        w64 /= np.linalg.norm(w64, axis=0, keepdims=True)
        w32 = jnp.asarray(w64.astype(np.float32))
        labels = jnp.arange(batch, dtype=jnp.int32)
        sign = 1.0 if angle == 0.0 else -1.0
        emb32 = jnp.asarray((sign * w64[:, np.asarray(labels)].T).astype(np.float32))

        arc = ArcFaceLoss(
            num_classes=num_classes, embedding_dim=dim, margin=0.5, scale=8.0, rngs=nnx.Rngs(43)
        )
        arc._weight[...] = w32
        graphdef, state = nnx.split(arc)

        with jax.debug_nans(True):
            val, (grad_e, grad_s) = jax.value_and_grad(
                lambda e, s: nnx.merge(graphdef, s)(e, labels), argnums=(0, 1)
            )(emb32, state)
        assert bool(jnp.isfinite(val))
        assert bool(jnp.all(jnp.isfinite(grad_e)))
        assert bool(jnp.all(jnp.isfinite(jax.tree.leaves(grad_s)[0])))


class TestReductionAndNarrowDtypes:
    """Tests for reduction='sum', bfloat16 promotion, and chunked pairwise distances."""

    @pytest.mark.parametrize("loss_name", ["ContrastiveLoss", "TripletMarginLoss", "NTXentLoss"])
    def test_sum_reduction_equals_mean_times_count(self, loss_name: str) -> None:
        """reduction='sum' matches reduction='mean' times counted elements and float64 loop."""
        rng = np.random.default_rng(186)
        emb = jnp.asarray(rng.standard_normal((10, 16)).astype(np.float32))
        # Includes two singleton anchors (labels 4, 5) to verify masked count in NTXentLoss.
        labels = jnp.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 5], dtype=jnp.int32)
        labels_np = np.asarray(labels)

        if loss_name == "ContrastiveLoss":
            loss_mean = ContrastiveLoss(margin=5.0, reduction="mean")
            loss_sum = ContrastiveLoss(margin=5.0, reduction="sum")

            def ref_mean(e: jax.Array) -> jax.Array:
                return _ref_contrastive(e, labels, 5.0, reduction="mean")

            def ref_sum(e: jax.Array) -> jax.Array:
                return _ref_contrastive(e, labels, 5.0, reduction="sum")

            count = 10 * 9 // 2
        elif loss_name == "TripletMarginLoss":
            loss_mean = TripletMarginLoss(margin=2.0, reduction="mean")
            loss_sum = TripletMarginLoss(margin=2.0, reduction="sum")

            def ref_mean(e: jax.Array) -> jax.Array:
                return _ref_triplet(e, labels, 2.0, reduction="mean")

            def ref_sum(e: jax.Array) -> jax.Array:
                return _ref_triplet(e, labels, 2.0, reduction="sum")

            count = sum(
                1
                for a in range(10)
                for p in range(10)
                if p != a and labels_np[p] == labels_np[a]
                for neg in range(10)
                if labels_np[neg] != labels_np[a]
            )
        else:
            loss_mean = NTXentLoss(temperature=0.07, reduction="mean")
            loss_sum = NTXentLoss(temperature=0.07, reduction="sum")

            def ref_mean(e: jax.Array) -> jax.Array:
                return _ref_ntxent(e, labels, 0.07, reduction="mean")

            def ref_sum(e: jax.Array) -> jax.Array:
                return _ref_ntxent(e, labels, 0.07, reduction="sum")

            count = 8

        _assert_val_and_grad_match(
            lambda e: loss_mean(e, labels), ref_mean, emb, what=f"{loss_name} mean"
        )
        _assert_val_and_grad_match(
            lambda e: loss_sum(e, labels), ref_sum, emb, what=f"{loss_name} sum"
        )
        val_mean = loss_mean(emb, labels)
        val_sum = loss_sum(emb, labels)
        assert_forward_error(
            val_sum,
            np.float64(float(val_mean) * count),
            condition=2.0,
            what=f"{loss_name} sum == mean * count ({count})",
        )

    @pytest.mark.parametrize(
        ("loss_name", "loss_fn", "ref_fn"),
        [
            (
                "ContrastiveLoss",
                ContrastiveLoss(margin=5.0),
                lambda e, lbl: _ref_contrastive(e, lbl, 5.0),
            ),
            (
                "TripletMarginLoss",
                TripletMarginLoss(margin=2.0),
                lambda e, lbl: _ref_triplet(e, lbl, 2.0),
            ),
            (
                "NTXentLoss",
                NTXentLoss(temperature=0.07),
                lambda e, lbl: _ref_ntxent(e, lbl, 0.07),
            ),
        ],
    )
    def test_bfloat16_promotes_to_float32_working_dtype(
        self,
        loss_name: str,
        loss_fn: MetricLearningLoss,
        ref_fn: Callable[[jax.Array, jax.Array], jax.Array],
    ) -> None:
        """Stateless losses promote bfloat16 inputs to float32 for accurate gradients."""
        rng = np.random.default_rng(187)
        emb_bf16 = jnp.asarray(rng.standard_normal((12, 32)), dtype=jnp.bfloat16)
        labels = jnp.asarray(np.arange(12) % 4, dtype=jnp.int32)

        val_bf, grad_bf = jax.value_and_grad(lambda e: loss_fn(e, labels))(emb_bf16)
        assert val_bf.dtype == jnp.float32
        with jax.enable_x64(True):
            val64, grad64 = jax.value_and_grad(lambda e: ref_fn(e, labels))(
                emb_bf16.astype(jnp.float64)
            )
            cond_val = float(
                mixed_condition_number(lambda e: ref_fn(e, labels), emb_bf16.astype(jnp.float64))
            )
        assert_forward_error(val_bf, val64, condition=cond_val, what=f"{loss_name} bfloat16 val")
        # Computing in float32 leaves only final rounding to bfloat16 (ratio < 1.0 of u_bf16).
        grad_ratio = forward_error_ratio(grad_bf, grad64, condition=1.0)
        assert grad_ratio < 1.0, (
            f"{loss_name} bfloat16 grad ratio {grad_ratio:.3f} >= 1.0 (expected float32 internal math)"
        )

    def test_chunked_pairwise_distance_memory_and_empty_inputs(self) -> None:
        """Shared chunked _pairwise_distances bounds HLO temp memory and handles empty arrays."""
        empty = jnp.empty((0, 8), dtype=jnp.float32)
        non_empty = jnp.ones((4, 8), dtype=jnp.float32)
        assert _pairwise_distances(empty).shape == (0, 0)
        assert _pairwise_distances(empty, non_empty).shape == (0, 4)
        assert _pairwise_distances(non_empty, empty).shape == (4, 0)

        rng = np.random.default_rng(188)
        emb_big = jnp.asarray(rng.standard_normal((256, 512)).astype(np.float32))
        labels_big = jnp.asarray(np.arange(256) % 1000, dtype=jnp.int32)
        pnca = ProxyNCALoss(num_classes=1000, embedding_dim=512, rngs=nnx.Rngs(188))
        graphdef, state = nnx.split(pnca)

        val_compiled = (
            jax.jit(lambda e, s: nnx.merge(graphdef, s)(e, labels_big))
            .lower(emb_big, state)
            .compile()
        )
        vg_compiled = (
            jax.jit(
                jax.value_and_grad(
                    lambda e, s: nnx.merge(graphdef, s)(e, labels_big), argnums=(0, 1)
                )
            )
            .lower(emb_big, state)
            .compile()
        )
        # Unchunked broadcast requires ~503 MiB (val) and ~1005 MiB (val+grad).
        assert _DISTANCE_CHUNK_SIZE == 64
        limit_bytes = 192 * 1024 * 1024
        val_mem = val_compiled.memory_analysis()
        vg_mem = vg_compiled.memory_analysis()
        assert val_mem is not None
        assert vg_mem is not None
        assert int(val_mem.temp_size_in_bytes) < limit_bytes
        assert int(vg_mem.temp_size_in_bytes) < limit_bytes

        emb256 = jnp.asarray(rng.standard_normal((256, 128)).astype(np.float32))
        labels256 = jnp.asarray(np.arange(256) % 8, dtype=jnp.int32)
        c_loss = ContrastiveLoss(margin=1.0)
        c_vg = jax.jit(jax.value_and_grad(lambda e: c_loss(e, labels256))).lower(emb256).compile()
        # Unchunked broadcast requires ~35 MiB (val+grad).
        c_mem = c_vg.memory_analysis()
        assert c_mem is not None
        assert int(c_mem.temp_size_in_bytes) < 12 * 1024 * 1024

    @pytest.mark.parametrize("scale", [1e-30, 1e-12, 1.0, 1e18, 1e30])
    @pytest.mark.parametrize("two_arrays", [False, True])
    def test_pairwise_distances_scaled_accuracy_jvp_and_grad(
        self,
        scale: float,
        two_arrays: bool,
    ) -> None:
        """_pairwise_distances values, rev-mode grad, and fwd-mode jvp match float64."""
        rng = np.random.default_rng(189)
        s = jnp.float32(scale)
        x = jnp.asarray(rng.standard_normal((8, 16)).astype(np.float32)) * s
        y = jnp.asarray(rng.standard_normal((6, 16)).astype(np.float32)) * s
        weights = jnp.asarray(
            rng.uniform(0.5, 1.5, size=(8, 6 if two_arrays else 8)).astype(np.float32)
        )
        tx = jnp.asarray(rng.standard_normal((8, 16)).astype(np.float32)) * s
        ty = jnp.asarray(rng.standard_normal((6, 16)).astype(np.float32)) * s

        primals: tuple[jax.Array, ...] = (x, y) if two_arrays else (x,)
        tangents: tuple[jax.Array, ...] = (tx, ty) if two_arrays else (tx,)

        def dist_f32(*args: jax.Array) -> jax.Array:
            return _pairwise_distances(*args)

        def ref_dist(*args: jax.Array) -> jax.Array:
            if two_arrays:
                return _ref_pairwise_distances_xy(args[0], args[1], self_batch=False)
            return _ref_pairwise_distances_xy(args[0], args[0], self_batch=True)

        d32 = dist_f32(*primals)
        with jax.enable_x64(True):
            primals64 = tuple(a.astype(jnp.float64) for a in primals)
            tangents64 = tuple(t.astype(jnp.float64) for t in tangents)
            w64 = weights.astype(jnp.float64)
            d64 = ref_dist(*primals64)
            cond_d = float(mixed_condition_number(ref_dist, *primals64))
            _, jvp64 = jax.jvp(lambda *args: jnp.sum(w64 * ref_dist(*args)), primals64, tangents64)
            cond_jvp = float(
                mixed_condition_number(
                    lambda *args: jax.jvp(
                        lambda *zs: jnp.sum(w64 * ref_dist(*zs)), args, tangents64
                    )[1],
                    *primals64,
                )
            )

        label = f"_pairwise_distances(two={two_arrays}, scale={scale:g})"
        assert_forward_error(d32, d64, condition=cond_d, what=f"{label} dist")
        _assert_val_and_grad_match(
            lambda *args: jnp.sum(weights * dist_f32(*args)),
            lambda *args: jnp.sum(w64 * ref_dist(*args)),
            *primals,
            what=f"{label} grad",
        )
        _, jvp32 = jax.jvp(lambda *args: jnp.sum(weights * dist_f32(*args)), primals, tangents)
        assert_forward_error(jvp32, jvp64, condition=cond_jvp, what=f"{label} jvp")

    def test_pairwise_distances_coincident_and_nonfinite_row_isolation(self) -> None:
        """Coincident points have 0 distance/grad; one NaN/inf row leaves other rows unchanged."""
        coinc = jnp.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=jnp.float32)
        d_coinc = _pairwise_distances(coinc)
        assert bool(jnp.all(d_coinc == 0.0))
        grad_coinc = jax.grad(lambda a: jnp.sum(_pairwise_distances(a)))(coinc)
        assert bool(jnp.all(grad_coinc == 0.0))

        clean = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, -1.0]], dtype=jnp.float32)
        clean_d = _pairwise_distances(clean)
        for bad_val in (jnp.nan, jnp.inf, -jnp.inf):
            dirty = clean.at[2, 0].set(bad_val)
            dirty_d = _pairwise_distances(dirty)
            assert bool(jnp.array_equal(dirty_d[:2, :2], clean_d[:2, :2]))
            assert not bool(jnp.isfinite(dirty_d[0, 2]))
            assert not bool(jnp.isfinite(dirty_d[2, 0]))


# ---------------------------------------------------------------------------
# 2. Anchors without positives (NTXentLoss) and empty rows (ProxyAnchorLoss)
# ---------------------------------------------------------------------------


class TestMissingPositivesAndEmptyRows:
    """Anchors without positives and classes without samples are excluded cleanly."""

    @pytest.mark.parametrize("reduction", ["mean", "sum"])
    def test_ntxent_anchor_without_positive_excluded(self, reduction: str) -> None:
        rng = np.random.default_rng(1791)
        emb = jnp.asarray(rng.standard_normal((10, 16)).astype(np.float32))
        # Indices 0..7 have positives (classes 0..3); indices 8, 9 are singletons.
        labels = jnp.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 5], dtype=jnp.int32)
        loss_fn = NTXentLoss(temperature=0.07, reduction=reduction)

        _assert_val_and_grad_match(
            lambda e: loss_fn(e, labels),
            lambda e: _ref_ntxent(e, labels, 0.07, reduction=reduction),
            emb,
            what=f"NTXentLoss singleton exclusion ({reduction})",
        )

        # Relabeling singleton anchors to other unused class IDs leaves loss and grad unchanged.
        labels_alt = jnp.array([0, 0, 1, 1, 2, 2, 3, 3, 40, 50], dtype=jnp.int32)
        v1, g1 = jax.value_and_grad(lambda e: loss_fn(e, labels))(emb)
        v2, g2 = jax.value_and_grad(lambda e: loss_fn(e, labels_alt))(emb)
        assert float(v1) == float(v2)
        assert bool(jnp.array_equal(g1, g2))

    @pytest.mark.parametrize("reduction", ["mean", "sum"])
    def test_ntxent_no_positives_returns_zero_and_zero_grad(self, reduction: str) -> None:
        rng = np.random.default_rng(1792)
        emb = jnp.asarray(rng.standard_normal((6, 8)).astype(np.float32))
        labels = jnp.arange(6, dtype=jnp.int32)
        loss_fn = NTXentLoss(temperature=0.07, reduction=reduction)
        val, grad = jax.value_and_grad(lambda e: loss_fn(e, labels))(emb)
        assert float(val) == 0.0
        assert bool(jnp.all(grad == 0.0))

    @pytest.mark.parametrize("reduction", ["mean", "sum"])
    def test_ntxent_single_sample_returns_zero_and_zero_grad(self, reduction: str) -> None:
        emb = jnp.array([[1.0, 2.0, 3.0]], dtype=jnp.float32)
        labels = jnp.array([0], dtype=jnp.int32)
        loss_fn = NTXentLoss(temperature=0.07, reduction=reduction)
        with jax.debug_nans(True):
            val, grad = jax.value_and_grad(lambda e: loss_fn(e, labels))(emb)
        assert float(val) == 0.0
        assert bool(jnp.all(grad == 0.0))

    def test_proxy_anchor_missing_classes_and_single_class_batch(self) -> None:
        """Unrepresented classes and all-same-class batches stay accurate under debug_nans."""
        rng = np.random.default_rng(1793)
        emb = jnp.asarray(rng.standard_normal((8, 12)).astype(np.float32))
        loss_fn = ProxyAnchorLoss(
            num_classes=5, embedding_dim=12, margin=0.1, scale=100.0, rngs=nnx.Rngs(1793)
        )
        proxies = loss_fn._proxies[...]
        graphdef, base_state = nnx.split(loss_fn)

        for label_desc, labels in (
            ("missing classes", jnp.array([0, 0, 1, 1, 0, 1, 0, 1], dtype=jnp.int32)),
            ("all same class", jnp.zeros((8,), dtype=jnp.int32)),
        ):

            def call_f32(e: jax.Array, p: jax.Array, lbl: jax.Array = labels) -> jax.Array:
                state = jax.tree.map(lambda _: p, base_state)
                return nnx.merge(graphdef, state)(e, lbl)

            with jax.debug_nans(True):
                _assert_val_and_grad_match(
                    call_f32,
                    lambda e, p, lbl=labels: _ref_proxy_anchor(e, p, lbl, margin=0.1, scale=100.0),
                    emb,
                    proxies,
                    what=f"ProxyAnchorLoss ({label_desc})",
                )


# ---------------------------------------------------------------------------
# 3. Jaxpr product precision check across all 7 losses
# ---------------------------------------------------------------------------


def _loss_specs() -> list[tuple[str, Callable[[], _LearningLoss], bool]]:
    """Return ``(name, factory, is_nnx_module)`` for all 7 metric learning losses."""
    return [
        ("ContrastiveLoss", lambda: ContrastiveLoss(margin=1.0), False),
        ("TripletMarginLoss", lambda: TripletMarginLoss(margin=0.2), False),
        ("NTXentLoss", lambda: NTXentLoss(temperature=0.07), False),
        (
            "ArcFaceLoss",
            lambda: ArcFaceLoss(num_classes=4, embedding_dim=8, rngs=nnx.Rngs(0)),
            True,
        ),
        (
            "CosFaceLoss",
            lambda: CosFaceLoss(num_classes=4, embedding_dim=8, rngs=nnx.Rngs(1)),
            True,
        ),
        (
            "ProxyNCALoss",
            lambda: ProxyNCALoss(num_classes=4, embedding_dim=8, rngs=nnx.Rngs(2)),
            True,
        ),
        (
            "ProxyAnchorLoss",
            lambda: ProxyAnchorLoss(num_classes=4, embedding_dim=8, rngs=nnx.Rngs(3)),
            True,
        ),
    ]


@pytest.mark.parametrize(
    ("name", "factory", "is_nnx"),
    _loss_specs(),
    ids=[spec[0] for spec in _loss_specs()],
)
def test_learning_loss_product_precision_is_highest(
    name: str,
    factory: Callable[[], _LearningLoss],
    is_nnx: bool,
) -> None:
    """No inexact dot_general or conv_general_dilated runs without Precision.HIGHEST."""
    emb, labels = _sample_batch(seed=200, batch_size=8, dim=8, num_classes=4)
    loss_obj = factory()

    if not is_nnx:

        def val_fn(e: jax.Array) -> jax.Array:
            return loss_obj(e, labels)

        for label, traced in (
            ("value", val_fn),
            ("grad", jax.grad(val_fn)),
            ("grad(jit)", jax.grad(jax.jit(val_fn))),
        ):
            offenders = _non_highest_products(jax.make_jaxpr(traced)(emb).jaxpr)
            assert offenders == [], f"{name} ({label}) non-HIGHEST products: {offenders}"
    else:
        graphdef, state = nnx.split(loss_obj)

        def nnx_val_fn(e: jax.Array, s: nnx.State) -> jax.Array:
            return nnx.merge(graphdef, s)(e, labels)

        for label, traced in (
            ("value", nnx_val_fn),
            ("grad", jax.grad(nnx_val_fn, argnums=(0, 1))),
            ("grad(jit)", jax.grad(jax.jit(nnx_val_fn), argnums=(0, 1))),
        ):
            offenders = _non_highest_products(jax.make_jaxpr(traced)(emb, state).jaxpr)
            assert offenders == [], f"{name} ({label}) non-HIGHEST products: {offenders}"


# ---------------------------------------------------------------------------
# 4. Transform composability: jit, vmap, scan, grad of each, checkpoint, nnx.jit
# ---------------------------------------------------------------------------


def _build_loss_and_ref(
    name: str,
) -> tuple[_LearningLoss, Callable[..., jax.Array], bool]:
    """Construct a float32 loss instance and matching float64 reference function."""
    builders: dict[str, Callable[[], tuple[_LearningLoss, Callable[..., jax.Array], bool]]] = {
        "ContrastiveLoss": lambda: (
            ContrastiveLoss(margin=5.0),
            lambda e, lbl: _ref_contrastive(e, lbl, 5.0),
            False,
        ),
        "TripletMarginLoss": lambda: (
            TripletMarginLoss(margin=2.0),
            lambda e, lbl: _ref_triplet(e, lbl, 2.0),
            False,
        ),
        "NTXentLoss": lambda: (
            NTXentLoss(temperature=0.07),
            lambda e, lbl: _ref_ntxent(e, lbl, 0.07),
            False,
        ),
        "ArcFaceLoss": lambda: (
            ArcFaceLoss(num_classes=4, embedding_dim=8, margin=0.5, scale=64.0, rngs=nnx.Rngs(30)),
            lambda e, w, lbl: _ref_arcface(e, w, lbl, 0.5, 64.0),
            True,
        ),
        "CosFaceLoss": lambda: (
            CosFaceLoss(num_classes=4, embedding_dim=8, margin=0.35, scale=64.0, rngs=nnx.Rngs(31)),
            lambda e, w, lbl: _ref_cosface(e, w, lbl, 0.35, 64.0),
            True,
        ),
        "ProxyNCALoss": lambda: (
            ProxyNCALoss(num_classes=4, embedding_dim=8, rngs=nnx.Rngs(32)),
            _ref_proxynca,
            True,
        ),
        "ProxyAnchorLoss": lambda: (
            ProxyAnchorLoss(
                num_classes=4, embedding_dim=8, margin=0.1, scale=100.0, rngs=nnx.Rngs(33)
            ),
            lambda e, p, lbl: _ref_proxy_anchor(e, p, lbl, 0.1, 100.0),
            True,
        ),
    }
    return builders[name]()


_ALL_LOSS_NAMES = [spec[0] for spec in _loss_specs()]


def _check_stateless_transforms(
    name: str,
    loss_obj: MetricLearningLoss,
    ref_fn: Callable[..., jax.Array],
    emb_batches: jax.Array,
    lbl_batches: jax.Array,
) -> None:
    """Verify jit, checkpoint, nnx.jit, vmap, scan, and gradients on a stateless loss."""
    emb0, lbl0 = emb_batches[0], lbl_batches[0]

    def single(e: jax.Array, lbl: jax.Array) -> jax.Array:
        return loss_obj(e, lbl)

    def ref_single(e: jax.Array) -> jax.Array:
        return ref_fn(e, lbl0)

    def ref_batched(es: jax.Array) -> jax.Array:
        return jnp.sum(jax.vmap(lambda e_b: ref_fn(e_b, lbl0))(es))

    single_ref = _compute_ref_and_conditions(ref_single, emb0)
    batched_ref = _compute_ref_and_conditions(ref_batched, emb_batches)

    v, g = jax.value_and_grad(jax.jit(lambda e: single(e, lbl0)), argnums=(0,))(emb0)
    _assert_matches_ref(v, g, single_ref, what=f"{name} jit")

    v, g = jax.value_and_grad(jax.checkpoint(lambda e: single(e, lbl0)), argnums=(0,))(emb0)
    _assert_matches_ref(v, g, single_ref, what=f"{name} checkpoint")

    @nnx.jit
    def nnx_jitted(e: jax.Array) -> jax.Array:
        return single(e, lbl0)

    v, g = jax.value_and_grad(nnx_jitted, argnums=(0,))(emb0)
    _assert_matches_ref(v, g, single_ref, what=f"{name} nnx.jit")

    v, g = jax.value_and_grad(lambda es: jnp.sum(jax.vmap(single)(es, lbl_batches)), argnums=(0,))(
        emb_batches
    )
    _assert_matches_ref(v, g, batched_ref, what=f"{name} vmap")

    def scan_loss(es: jax.Array) -> jax.Array:
        def step(carry: jax.Array, xs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, None]:
            e_b, l_b = xs
            return carry + single(e_b, l_b), None

        total, _ = jax.lax.scan(step, jnp.zeros((), dtype=es.dtype), (es, lbl_batches))
        return total

    v, g = jax.value_and_grad(scan_loss, argnums=(0,))(emb_batches)
    _assert_matches_ref(v, g, batched_ref, what=f"{name} scan")


def _check_nnx_transforms(
    name: str,
    loss_obj: _NNXLoss,
    ref_fn: Callable[..., jax.Array],
    emb_batches: jax.Array,
    lbl_batches: jax.Array,
) -> None:
    """Verify jit, checkpoint, vmap, scan, nnx.jit, and gradients on an NNX module loss."""
    emb0, lbl0 = emb_batches[0], lbl_batches[0]
    param_attr = "_weight" if hasattr(loss_obj, "_weight") else "_proxies"
    param0 = getattr(loss_obj, param_attr)[...]
    graphdef, base_state = nnx.split(loss_obj)

    def single_nnx(e: jax.Array, p: jax.Array, lbl: jax.Array) -> jax.Array:
        state = jax.tree.map(lambda _: p, base_state)
        return nnx.merge(graphdef, state)(e, lbl)

    def ref_single_nnx(e: jax.Array, p: jax.Array) -> jax.Array:
        return ref_fn(e, p, lbl0)

    def ref_batched_nnx(es: jax.Array, p: jax.Array) -> jax.Array:
        return jnp.sum(jax.vmap(lambda e_b: ref_fn(e_b, p, lbl0))(es))

    single_ref = _compute_ref_and_conditions(ref_single_nnx, emb0, param0)
    batched_ref = _compute_ref_and_conditions(ref_batched_nnx, emb_batches, param0)

    v, g = jax.value_and_grad(jax.jit(lambda e, p: single_nnx(e, p, lbl0)), argnums=(0, 1))(
        emb0, param0
    )
    _assert_matches_ref(v, g, single_ref, what=f"{name} jit")

    v, g = jax.value_and_grad(jax.checkpoint(lambda e, p: single_nnx(e, p, lbl0)), argnums=(0, 1))(
        emb0, param0
    )
    _assert_matches_ref(v, g, single_ref, what=f"{name} checkpoint")

    v, g = jax.value_and_grad(
        lambda es, p: jnp.sum(jax.vmap(lambda e_b, l_b: single_nnx(e_b, p, l_b))(es, lbl_batches)),
        argnums=(0, 1),
    )(emb_batches, param0)
    _assert_matches_ref(v, g, batched_ref, what=f"{name} vmap")

    def scan_nnx(es: jax.Array, p: jax.Array) -> jax.Array:
        def step(carry: jax.Array, xs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, None]:
            e_b, l_b = xs
            return carry + single_nnx(e_b, p, l_b), None

        total, _ = jax.lax.scan(step, jnp.zeros((), dtype=es.dtype), (es, lbl_batches))
        return total

    v, g = jax.value_and_grad(scan_nnx, argnums=(0, 1))(emb_batches, param0)
    _assert_matches_ref(v, g, batched_ref, what=f"{name} scan")

    @nnx.jit
    def nnx_jitted_val_grad(
        mod: nnx.Module,
        e: jax.Array,
    ) -> tuple[jax.Array, tuple[nnx.State, jax.Array]]:
        return nnx.value_and_grad(lambda m, x: m(x, lbl0), argnums=(0, 1))(mod, e)

    val_nnx, (grad_mod, grad_emb) = nnx_jitted_val_grad(loss_obj, emb0)
    grad_param = jnp.asarray(jax.tree.leaves(grad_mod)[0])
    _assert_matches_ref(val_nnx, (grad_emb, grad_param), single_ref, what=f"{name} nnx.jit")


@pytest.mark.parametrize("name", _ALL_LOSS_NAMES)
def test_learning_loss_transforms(name: str) -> None:
    """Every loss composes under jit, vmap, scan, grad of each, checkpoint, and nnx.jit."""
    rng = np.random.default_rng(300)
    num_batches, batch_size, dim, num_classes = 3, 8, 8, 4
    emb_batches = jnp.asarray(
        rng.standard_normal((num_batches, batch_size, dim)).astype(np.float32)
    )
    lbl_batches = jnp.broadcast_to(
        jnp.asarray(np.arange(batch_size) % num_classes, dtype=jnp.int32),
        (num_batches, batch_size),
    )
    loss_obj, ref_fn, _is_nnx = _build_loss_and_ref(name)
    if isinstance(loss_obj, MetricLearningLoss):
        _check_stateless_transforms(name, loss_obj, ref_fn, emb_batches, lbl_batches)
    else:
        _check_nnx_transforms(name, loss_obj, ref_fn, emb_batches, lbl_batches)
