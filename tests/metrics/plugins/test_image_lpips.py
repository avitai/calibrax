"""Reference parity, numerical accuracy, and transform tests for LPIPSMetric (#140)."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, unit_roundoff

from calibrax.metrics.plugins.image import (
    LPIPS_BACKBONE_CHANNELS,
    LPIPSBackbone,
    LPIPSMetric,
    scale_lpips_images,
)


_FIXTURE_PATH = Path(__file__).parent / "fixtures" / "lpips_v01_reference.npz"


def _lpips_eq1_float64(
    features_a: list[np.ndarray],
    features_b: list[np.ndarray],
    weights: list[np.ndarray],
    eps: float = 1e-10,
) -> np.ndarray:
    """Evaluate Zhang et al. (2018, Eq. 1) in float64 NumPy."""
    total = np.zeros(features_a[0].shape[0], dtype=np.float64)
    for feat_a, feat_b, w in zip(features_a, features_b, weights, strict=True):
        fa = feat_a.astype(np.float64)
        fb = feat_b.astype(np.float64)
        na = np.sqrt(np.sum(fa**2, axis=-1, keepdims=True))
        nb = np.sqrt(np.sum(fb**2, axis=-1, keepdims=True))
        ya = fa / (na + eps)
        yb = fb / (nb + eps)
        diff_sq = (ya - yb) ** 2
        weighted = np.einsum("bhwc,c->bhw", diff_sq, w.astype(np.float64))
        total = total + np.mean(weighted, axis=(1, 2))
    return total


def test_lpips_matches_zhang_2018_eq1_reference() -> None:
    """compute_per_sample matches float64 Zhang et al. (2018) Eq. 1 and gives 0 on identical inputs."""
    rng = np.random.default_rng(7)
    channels = (8, 16)
    batch_size = 4
    feats_a_np = [rng.standard_normal((batch_size, 4, 4, c)).astype(np.float32) for c in channels]
    feats_b_np = [rng.standard_normal((batch_size, 4, 4, c)).astype(np.float32) for c in channels]
    weights_np = [rng.uniform(0.05, 0.9, size=(c,)).astype(np.float32) for c in channels]

    metric = LPIPSMetric(
        backbone=None, feature_channels=channels, pretrained=False, rngs=nnx.Rngs(0)
    )
    metric.load_weights(weights_np)

    feats_a = [jnp.asarray(f) for f in feats_a_np]
    feats_b = [jnp.asarray(f) for f in feats_b_np]
    expected = _lpips_eq1_float64(feats_a_np, feats_b_np, weights_np)

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        got = metric.compute_per_sample(feats_a, feats_b)
        assert got.shape == (batch_size,)
        assert got.dtype == jnp.float32
        # Sum of non-negative terms with unit-normalized vectors: well-conditioned (kappa <= 16).
        assert_forward_error(got, expected, condition=16.0, what="LPIPS Zhang 2018 Eq. 1")

        identical = metric.compute_per_sample(feats_a, feats_a)
        assert float(jnp.max(jnp.abs(identical))) == 0.0

        # update() + compute() accumulates batch mean matching compute_per_sample().
        metric.update(features_a=feats_a, features_b=feats_b)
        mean_score = metric.compute()["lpips"]
        assert_forward_error(
            jnp.asarray(mean_score, dtype=jnp.float32),
            np.float64(np.mean(expected)),
            condition=16.0,
            what="LPIPS stateful batch mean",
        )


@pytest.mark.parametrize("backbone", ["alex", "vgg", "squeeze"])
def test_lpips_matches_reference_lpips_v01_fixtures(backbone: LPIPSBackbone) -> None:
    """Bundled v0.1 calibration weights reproduce lpips 0.1.4 outputs on fixed features."""
    fixture = np.load(_FIXTURE_PATH, allow_pickle=False)
    metric = LPIPSMetric(backbone=backbone)
    num_layers = len(LPIPS_BACKBONE_CHANNELS[backbone])
    feats_a = [jnp.asarray(fixture[f"{backbone}_feat_a_{i}"]) for i in range(num_layers)]
    feats_b = [jnp.asarray(fixture[f"{backbone}_feat_b_{i}"]) for i in range(num_layers)]
    expected = fixture[f"{backbone}_expected"]

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        got = jax.jit(metric.compute_per_sample)(feats_a, feats_b)

    assert got.shape == expected.shape
    assert float(got[1]) == 0.0
    # Both reference (PyTorch float32) and JAX float32 accumulate 5-7 layers over up to 512
    # non-negative channel terms -> O(sqrt(C)) float32 rounding around ~10 u.
    u32 = unit_roundoff(jnp.float32)
    max_diff = float(np.max(np.abs(np.asarray(got) - expected)))
    assert max_diff <= 30.0 * u32 * float(np.max(np.abs(expected)))


def test_scale_lpips_images_matches_reference_scaling_layer() -> None:
    """scale_lpips_images matches lpips 0.1.4 ScalingLayer for [-1, 1] and [0, 1] inputs."""
    fixture = np.load(_FIXTURE_PATH, allow_pickle=False)
    u32 = unit_roundoff(jnp.float32)

    with jax.numpy_dtype_promotion("strict"):
        out_m1_1 = scale_lpips_images(jnp.asarray(fixture["scaling_in_m1_1"]), normalize=False)
        out_0_1 = scale_lpips_images(jnp.asarray(fixture["scaling_in_0_1"]), normalize=True)

    ref_m1_1 = fixture["scaling_out_m1_1"]
    ref_0_1 = fixture["scaling_out_0_1"]
    assert float(np.max(np.abs(np.asarray(out_m1_1) - ref_m1_1))) <= 4.0 * u32 * float(
        np.max(np.abs(ref_m1_1))
    )
    assert float(np.max(np.abs(np.asarray(out_0_1) - ref_0_1))) <= 8.0 * u32 * float(
        np.max(np.abs(ref_0_1))
    )


def test_lpips_zero_feature_vector_value_and_gradient() -> None:
    """Zero feature vectors give exact 0.0 identical score and finite gradients under debug_nans."""
    metric = LPIPSMetric(backbone=None, feature_channels=(4,), pretrained=False, rngs=nnx.Rngs(0))
    metric.load_weights([np.array([0.25, 0.5, 0.75, 1.0], dtype=np.float32)])

    zeros = [jnp.zeros((2, 2, 2, 4), dtype=jnp.float32)]
    nonzero = [jnp.ones((2, 2, 2, 4), dtype=jnp.float32)]

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        # Identical zero vectors: exact 0 value and exact 0 gradient.
        val_zero, grad_zero = jax.value_and_grad(
            lambda fa: jnp.sum(metric.compute_per_sample(fa, zeros))
        )(zeros)
        assert float(val_zero) == 0.0
        assert bool(jnp.array_equal(grad_zero[0], jnp.zeros_like(zeros[0])))

        # Zero vs nonzero: finite value and finite gradient (no 0/0 NaN).
        val_asym, grad_asym = jax.value_and_grad(
            lambda fa: jnp.sum(metric.compute_per_sample(fa, nonzero))
        )(zeros)
        assert bool(jnp.isfinite(val_asym))
        assert bool(jnp.all(jnp.isfinite(grad_asym[0])))


def test_lpips_uncalibrated_fails_outside_fitting_mode_and_clamps_weights() -> None:
    """Uncalibrated metric fails in eval mode, runs in train mode, and clamps negative weights."""
    metric = LPIPSMetric(backbone=None, feature_channels=(4,), pretrained=False, rngs=nnx.Rngs(0))
    feats_a = [jnp.ones((2, 2, 2, 4), dtype=jnp.float32)]
    feats_b = [jnp.ones((2, 2, 2, 4), dtype=jnp.float32) * jnp.float32(0.5)]

    with pytest.raises(RuntimeError, match="uninitialized"):
        metric.compute_per_sample(feats_a, feats_b)
    with pytest.raises(RuntimeError, match="uninitialized"):
        metric.update(features_a=feats_a, features_b=feats_b)

    metric.train()
    train_out = metric.compute_per_sample(feats_a, feats_b)
    assert train_out.shape == (2,)
    assert bool(jnp.all(jnp.isfinite(train_out)))

    # Clamping matches lpips 0.1.4 post-step projection (not a forward reparameterization).
    metric._layer_weights[0].kernel[...] = jnp.array(
        [[-0.3], [0.2], [-1.0], [0.5]], dtype=jnp.float32
    )
    metric.clamp_weights()
    assert bool(
        jnp.array_equal(
            metric._layer_weights[0].kernel[...],
            jnp.array([[0.0], [0.2], [0.0], [0.5]], dtype=jnp.float32),
        )
    )

    with pytest.raises(ValueError, match="non-negative"):
        metric.load_weights([np.array([-0.1, 0.2, 0.3, 0.4], dtype=np.float32)])


def test_lpips_transforms_jit_vmap_grad_jvp_and_nnx_jit() -> None:
    """compute_per_sample composes under jit, vmap, grad, jvp, and nnx.jit."""
    metric = LPIPSMetric(backbone="vgg")
    rng = np.random.default_rng(11)
    channels = LPIPS_BACKBONE_CHANNELS["vgg"]
    feats_a = [jnp.asarray(rng.standard_normal((3, 2, 2, c)), dtype=jnp.float32) for c in channels]
    feats_b = [jnp.asarray(rng.standard_normal((3, 2, 2, c)), dtype=jnp.float32) for c in channels]

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        eager = metric.compute_per_sample(feats_a, feats_b)
        jitted = jax.jit(metric.compute_per_sample)(feats_a, feats_b)
        vmapped = jax.vmap(metric.compute_per_sample)(feats_a, feats_b)

        @nnx.jit
        def _nnx_eval(m: LPIPSMetric, fa: list[jax.Array], fb: list[jax.Array]) -> jax.Array:
            return m.compute_per_sample(fa, fb)

        nnx_jitted = _nnx_eval(metric, feats_a, feats_b)
        u32 = unit_roundoff(jnp.float32)
        for label, actual in [("jit", jitted), ("vmap", vmapped), ("nnx.jit", nnx_jitted)]:
            assert actual.shape == (3,), label
            assert float(jnp.max(jnp.abs(actual - eager))) <= 4.0 * u32 * float(
                jnp.max(jnp.abs(eager))
            )

        # Input JVP matches reverse-mode grad directional derivative.
        tangents = [jnp.ones_like(f) * jnp.float32(0.1) for f in feats_a]
        _, jvp_out = jax.jvp(
            lambda fa: jnp.sum(metric.compute_per_sample(fa, feats_b)), (feats_a,), (tangents,)
        )
        grad_in = jax.grad(lambda fa: jnp.sum(metric.compute_per_sample(fa, feats_b)))(feats_a)
        grad_dot = sum(jnp.sum(g * t) for g, t in zip(grad_in, tangents, strict=True))
        assert_forward_error(
            jvp_out, np.float64(grad_dot), condition=32.0, what="LPIPS jvp vs grad"
        )

        # Trainable parameter gradients under nnx.grad in fitting mode.
        metric.train()
        param_grads = nnx.grad(lambda m: jnp.mean(m.compute_per_sample(feats_a, feats_b)))(metric)
        for leaf in jax.tree.leaves(param_grads):
            assert bool(jnp.all(jnp.isfinite(leaf)))
            assert bool(jnp.all(leaf >= 0.0))
