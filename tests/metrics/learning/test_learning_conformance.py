"""Accuracy, precision, edge-case, and transform conformance tests for learning losses."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics._utils import _EPSILON_CLIP
from calibrax.metrics.learning._base import MetricLearningLoss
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
) -> jax.Array:
    distances = _ref_pairwise_distances(embeddings)
    n = embeddings.shape[0]
    same = labels[:, None] == labels[None, :]
    mask = jnp.triu(jnp.ones((n, n), dtype=bool), k=1)
    pos_loss = jnp.where(same, distances * distances, 0.0)
    neg_loss = jnp.where(~same, jnp.maximum(margin - distances, 0.0) ** 2, 0.0)
    return jnp.sum(jnp.where(mask, pos_loss + neg_loss, 0.0)) / jnp.sum(mask)


def _ref_triplet(
    embeddings: jax.Array,
    labels: jax.Array,
    margin: float,
) -> jax.Array:
    distances = _ref_pairwise_distances(embeddings)
    n = embeddings.shape[0]
    same = labels[:, None] == labels[None, :]
    ap_mask = same & ~jnp.eye(n, dtype=bool)
    an_mask = ~same
    valid = ap_mask[:, :, None] & an_mask[:, None, :]
    losses = jnp.maximum(distances[:, :, None] - distances[:, None, :] + margin, 0.0)
    return jnp.sum(jnp.where(valid, losses, 0.0)) / jnp.sum(valid)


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
    cos_theta = jnp.clip(en @ wn, -1.0 + _EPSILON_CLIP, 1.0 - _EPSILON_CLIP)
    theta = jnp.arccos(cos_theta)
    one_hot = jax.nn.one_hot(labels, cos_theta.shape[-1], dtype=cos_theta.dtype)
    logits = jnp.cos(theta + margin * one_hot) * scale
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


def _ref_proxy_anchor(
    embeddings: jax.Array,
    proxies: jax.Array,
    labels: jax.Array,
    margin: float,
    scale: float,
) -> jax.Array:
    num_classes = proxies.shape[0]
    en = _ref_normalize(embeddings, axis=-1)
    pn = _ref_normalize(proxies, axis=-1)
    sim = pn @ en.T
    pos_mask = labels[None, :] == jnp.arange(num_classes)[:, None]
    neg_mask = ~pos_mask

    def _sp_lse(vals: jax.Array, mask: jax.Array) -> jax.Array:
        has = jnp.any(mask, axis=1)
        first_col = jnp.arange(vals.shape[1]) == 0
        safe_mask = mask | ((~has[:, None]) & first_col[None, :])
        safe_vals = jnp.where(mask, vals, 0.0)
        lse = jax.nn.logsumexp(safe_vals, axis=1, where=safe_mask)
        return jnp.where(has, jax.nn.softplus(lse), 0.0)

    pos_loss = _sp_lse(-scale * (sim - margin), pos_mask)
    neg_loss = _sp_lse(scale * (sim + margin), neg_mask)
    has_pos = jnp.any(pos_mask, axis=1)
    num_valid = jnp.sum(has_pos)
    return jnp.where(
        num_valid > 0,
        jnp.sum(jnp.where(has_pos, pos_loss + neg_loss, 0.0)) / jnp.maximum(num_valid, 1.0),
        0.0,
    )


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
        """When an embedding aligns exactly with its proxy, distance is 0 with zero-floor bias."""
        pnca = ProxyNCALoss(num_classes=3, embedding_dim=4, rngs=nnx.Rngs(16))
        proxies = pnca._proxies[...]
        labels = jnp.array([0, 1, 2], dtype=jnp.int32)
        emb = proxies.copy()
        val32, grad32 = jax.value_and_grad(lambda e: pnca(e, labels))(emb)
        with jax.enable_x64(True):
            e64, p64 = emb.astype(jnp.float64), proxies.astype(jnp.float64)
            val64 = _ref_proxynca(e64, p64, labels)
            cond = mixed_condition_number(lambda e, p: _ref_proxynca(e, p, labels), e64, p64)
        assert_forward_error(val32, val64, condition=cond, what="ProxyNCALoss coincident value")
        assert bool(jnp.all(jnp.isfinite(grad32)))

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
        """Coincident anchor and positive have distance 0 and finite gradient."""
        emb = jnp.array([[0.0, 0.0], [0.0, 0.0], [0.5, 0.0]], dtype=jnp.float32)
        labels = jnp.array([0, 0, 1], dtype=jnp.int32)
        loss_fn = TripletMarginLoss(margin=1.0)
        val, grad = jax.value_and_grad(lambda e: loss_fn(e, labels))(emb)
        # d(a, p) = 0, d(a, n) = 0.5 -> loss = 0.5; d/d(d_ap) = 0 at coincident points.
        assert_forward_error(val, np.float64(0.5), condition=2.0, what="Triplet coincident value")
        assert bool(jnp.all(jnp.isfinite(grad)))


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
        return jnp.sum(jax.vmap(ref_fn)(es, lbl_batches))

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
        return jnp.sum(jax.vmap(lambda e_b, l_b: ref_fn(e_b, p, l_b))(es, lbl_batches))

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
