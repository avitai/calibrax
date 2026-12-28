"""Reference parity, numerical accuracy, and transform tests for LPIPSMetric (#140)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.math import safe_norm
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics.plugins.image import (
    load_lpips_backbone,
    LPIPS_BACKBONE_CHANNELS,
    LPIPSBackbone,
    LPIPSMetric,
    scale_lpips_images,
)


_FIXTURE_PATH = Path(__file__).parent / "fixtures" / "lpips_v01_reference.npz"
_VISION_FIXTURE_PATH = Path(__file__).parent / "fixtures" / "vision_backbones_reference.npz"


def _lpips_eq1_jax_float64(
    features_a: list[jax.Array],
    features_b: list[jax.Array],
    weights: list[jax.Array],
    eps: float = 1e-10,
) -> jax.Array:
    """Evaluate Zhang et al. (2018, Eq. 1) in float64 JAX for exact ref and condition numbers."""
    eps64 = jnp.asarray(eps, dtype=jnp.float64)
    total = jnp.zeros(features_a[0].shape[0], dtype=jnp.float64)
    for feat_a, feat_b, w in zip(features_a, features_b, weights, strict=True):
        fa = jnp.asarray(feat_a, dtype=jnp.float64)
        fb = jnp.asarray(feat_b, dtype=jnp.float64)
        na = safe_norm(fa, axis=-1, keepdims=True)
        nb = safe_norm(fb, axis=-1, keepdims=True)
        ya = fa / (na + eps64)
        yb = fb / (nb + eps64)
        diff_sq = (ya - yb) ** 2
        weighted = jnp.matmul(diff_sq, jnp.asarray(w, dtype=jnp.float64)[:, None])[..., 0]
        total = total + jnp.mean(weighted, axis=(1, 2))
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
    with jax.enable_x64(True):
        fa64 = [jnp.asarray(f, dtype=jnp.float64) for f in feats_a_np]
        fb64 = [jnp.asarray(f, dtype=jnp.float64) for f in feats_b_np]
        w64 = [jnp.asarray(w, dtype=jnp.float64) for w in weights_np]
        expected = np.asarray(_lpips_eq1_jax_float64(fa64, fb64, w64))
        cond = float(mixed_condition_number(_lpips_eq1_jax_float64, fa64, fb64, w64))
        mean_cond = float(
            mixed_condition_number(
                lambda a, b, w: jnp.mean(_lpips_eq1_jax_float64(a, b, w)), fa64, fb64, w64
            )
        )

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        got = metric.compute_per_sample(feats_a, feats_b)
        assert got.shape == (batch_size,)
        assert got.dtype == jnp.float32
        assert_forward_error(got, expected, condition=cond, what="LPIPS Zhang 2018 Eq. 1")

        identical = metric.compute_per_sample(feats_a, feats_a)
        assert float(jnp.max(jnp.abs(identical))) == 0.0

        # update() + compute() accumulates batch mean matching compute_per_sample().
        metric.update(features_a=feats_a, features_b=feats_b)
        mean_score = metric.compute()["lpips"]
        assert_forward_error(
            jnp.asarray(mean_score, dtype=jnp.float32),
            np.float64(np.mean(expected)),
            condition=mean_cond,
            what="LPIPS stateful batch mean",
        )


@pytest.mark.parametrize("backbone", ["alex", "vgg", "squeeze"])
def test_lpips_matches_reference_lpips_v01_fixtures(backbone: LPIPSBackbone) -> None:
    """Bundled v0.1 calibration weights reproduce float64 lpips 0.1.4 outputs on fixed features."""
    fixture = np.load(_FIXTURE_PATH, allow_pickle=False)
    metric = LPIPSMetric(backbone=backbone)
    num_layers = len(LPIPS_BACKBONE_CHANNELS[backbone])
    feats_a = [jnp.asarray(fixture[f"{backbone}_feat_a_{i}"]) for i in range(num_layers)]
    feats_b = [jnp.asarray(fixture[f"{backbone}_feat_b_{i}"]) for i in range(num_layers)]
    expected = fixture[f"{backbone}_expected"]
    assert expected.dtype == np.float64

    with jax.enable_x64(True):
        fa64 = [
            jnp.asarray(fixture[f"{backbone}_feat_a_{i}"], dtype=jnp.float64)
            for i in range(num_layers)
        ]
        fb64 = [
            jnp.asarray(fixture[f"{backbone}_feat_b_{i}"], dtype=jnp.float64)
            for i in range(num_layers)
        ]
        w64 = [jnp.asarray(p[...][:, 0], dtype=jnp.float64) for p in metric._layer_weights]
        cond = float(mixed_condition_number(_lpips_eq1_jax_float64, fa64, fb64, w64))

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        got = jax.jit(metric.compute_per_sample)(feats_a, feats_b)

    assert got.shape == expected.shape
    assert float(got[1]) == 0.0
    assert_forward_error(
        got, expected, condition=cond, what=f"LPIPS {backbone} v0.1 vs float64 lpips 0.1.4"
    )


def test_scale_lpips_images_matches_reference_scaling_layer() -> None:
    """scale_lpips_images matches float64 lpips 0.1.4 ScalingLayer for [-1, 1] and [0, 1] inputs."""
    fixture = np.load(_FIXTURE_PATH, allow_pickle=False)
    in_m1_1 = fixture["scaling_in_m1_1"]
    in_0_1 = fixture["scaling_in_0_1"]
    ref_m1_1 = fixture["scaling_out_m1_1"]
    ref_0_1 = fixture["scaling_out_0_1"]
    assert ref_m1_1.dtype == np.float64
    assert ref_0_1.dtype == np.float64

    with jax.enable_x64(True):
        cond_m1_1 = float(
            mixed_condition_number(
                lambda x: scale_lpips_images(x, normalize=False),
                jnp.asarray(in_m1_1, dtype=jnp.float64),
            )
        )
        cond_0_1 = float(
            mixed_condition_number(
                lambda x: scale_lpips_images(x, normalize=True),
                jnp.asarray(in_0_1, dtype=jnp.float64),
            )
        )

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        out_m1_1 = scale_lpips_images(jnp.asarray(in_m1_1), normalize=False)
        out_0_1 = scale_lpips_images(jnp.asarray(in_0_1), normalize=True)

    assert_forward_error(out_m1_1, ref_m1_1, condition=cond_m1_1, what="scale_lpips_images [-1, 1]")
    assert_forward_error(out_0_1, ref_0_1, condition=cond_0_1, what="scale_lpips_images [0, 1]")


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


def test_lpips_float16_zero_feature_maps_stay_finite() -> None:
    """float16 zero maps give exact 0.0 against zeros and finite scores against ones."""
    metric = LPIPSMetric(backbone="vgg")
    channels = LPIPS_BACKBONE_CHANNELS["vgg"]
    zeros = [jnp.zeros((1, 2, 2, c), dtype=jnp.float16) for c in channels]
    ones = [jnp.ones((1, 2, 2, c), dtype=jnp.float16) for c in channels]

    with jax.enable_x64(True):
        z64 = [jnp.zeros((1, 2, 2, c), dtype=jnp.float64) for c in channels]
        o64 = [jnp.ones((1, 2, 2, c), dtype=jnp.float64) for c in channels]
        w64 = [jnp.asarray(p[...][:, 0], dtype=jnp.float64) for p in metric._layer_weights]
        expected_asym = np.asarray(_lpips_eq1_jax_float64(z64, o64, w64))
        cond_asym = float(mixed_condition_number(_lpips_eq1_jax_float64, z64, o64, w64))

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        same = metric.compute_per_sample(zeros, zeros)
        asym = metric.compute_per_sample(zeros, ones)
        assert same.dtype == jnp.float16
        assert asym.dtype == jnp.float16
        assert float(same[0]) == 0.0
        assert bool(jnp.all(jnp.isfinite(asym)))
        assert_forward_error(
            asym, expected_asym, condition=cond_asym, what="LPIPS float16 zeros vs ones"
        )


def test_lpips_nnx_jit_update_and_empty_compute() -> None:
    """nnx.jit(update) accumulates across batches without tracer leaks and empty compute is nan."""
    metric = LPIPSMetric(backbone="vgg")
    assert math.isnan(metric.compute()["lpips"])

    rng = np.random.default_rng(42)
    channels = LPIPS_BACKBONE_CHANNELS["vgg"]
    b1_a = [jnp.asarray(rng.standard_normal((2, 2, 2, c)), dtype=jnp.float32) for c in channels]
    b1_b = [jnp.asarray(rng.standard_normal((2, 2, 2, c)), dtype=jnp.float32) for c in channels]
    b2_a = [jnp.asarray(rng.standard_normal((3, 2, 2, c)), dtype=jnp.float32) for c in channels]
    b2_b = [jnp.asarray(rng.standard_normal((3, 2, 2, c)), dtype=jnp.float32) for c in channels]

    @nnx.jit
    def _jit_update(m: LPIPSMetric, fa: list[jax.Array], fb: list[jax.Array]) -> None:
        m.update(features_a=fa, features_b=fb)

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        _jit_update(metric, b1_a, b1_b)
        _jit_update(metric, b2_a, b2_b)
        got = metric.compute()["lpips"]

        per_sample = jnp.concatenate(
            [metric.compute_per_sample(b1_a, b1_b), metric.compute_per_sample(b2_a, b2_b)],
            axis=0,
        )
        # Mean of 5 non-negative samples has condition number 1.0.
        assert_forward_error(
            jnp.asarray(got, dtype=jnp.float32),
            np.float64(np.mean(np.asarray(per_sample, dtype=np.float64))),
            condition=1.0,
            what="LPIPS nnx.jit(update) two-batch mean",
        )

    metric.reset()
    assert math.isnan(metric.compute()["lpips"])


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
    metric._layer_weights[0][...] = jnp.array([[-0.3], [0.2], [-1.0], [0.5]], dtype=jnp.float32)
    metric.clamp_weights()
    assert bool(
        jnp.array_equal(
            metric._layer_weights[0][...],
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

    with jax.enable_x64(True):
        fa64 = [jnp.asarray(f, dtype=jnp.float64) for f in feats_a]
        fb64 = [jnp.asarray(f, dtype=jnp.float64) for f in feats_b]
        w64 = [jnp.asarray(p[...][:, 0], dtype=jnp.float64) for p in metric._layer_weights]
        ref64 = np.asarray(_lpips_eq1_jax_float64(fa64, fb64, w64))
        cond = float(mixed_condition_number(_lpips_eq1_jax_float64, fa64, fb64, w64))

        tangents64 = [jnp.full_like(f, 0.1) for f in fa64]
        _, jvp_ref64 = jax.jvp(
            lambda fa: jnp.sum(_lpips_eq1_jax_float64(fa, fb64, w64)), (fa64,), (tangents64,)
        )
        jvp_cond = float(
            mixed_condition_number(
                lambda fa, fb, w, t: jax.jvp(
                    lambda a: jnp.sum(_lpips_eq1_jax_float64(a, fb, w)), (fa,), (t,)
                )[1],
                fa64,
                fb64,
                w64,
                tangents64,
            )
        )

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        eager = metric.compute_per_sample(feats_a, feats_b)
        jitted = jax.jit(metric.compute_per_sample)(feats_a, feats_b)
        vmapped = jax.vmap(metric.compute_per_sample)(feats_a, feats_b)

        @nnx.jit
        def _nnx_eval(m: LPIPSMetric, fa: list[jax.Array], fb: list[jax.Array]) -> jax.Array:
            return m.compute_per_sample(fa, fb)

        nnx_jitted = _nnx_eval(metric, feats_a, feats_b)
        for label, actual in [
            ("eager", eager),
            ("jit", jitted),
            ("vmap", vmapped),
            ("nnx.jit", nnx_jitted),
        ]:
            assert actual.shape == (3,), label
            assert_forward_error(actual, ref64, condition=cond, what=f"LPIPS {label} vs float64")

        # Input JVP and reverse-mode grad both match the float64 directional derivative.
        tangents = [jnp.ones_like(f) * jnp.float32(0.1) for f in feats_a]
        _, jvp_out = jax.jvp(
            lambda fa: jnp.sum(metric.compute_per_sample(fa, feats_b)), (feats_a,), (tangents,)
        )
        grad_in = jax.grad(lambda fa: jnp.sum(metric.compute_per_sample(fa, feats_b)))(feats_a)
        grad_dot = sum(jnp.sum(g * t) for g, t in zip(grad_in, tangents, strict=True))
        assert_forward_error(jvp_out, np.float64(jvp_ref64), condition=jvp_cond, what="LPIPS jvp")
        assert_forward_error(
            jnp.asarray(grad_dot, dtype=jnp.float32),
            np.float64(jvp_ref64),
            condition=jvp_cond,
            what="LPIPS grad dot",
        )

        # Trainable parameter gradients under nnx.grad in fitting mode.
        metric.train()
        param_grads = nnx.grad(lambda m: jnp.mean(m.compute_per_sample(feats_a, feats_b)))(metric)
        for leaf in jax.tree.leaves(param_grads):
            assert bool(jnp.all(jnp.isfinite(leaf)))
            assert bool(jnp.all(leaf >= 0.0))


@pytest.mark.parametrize("backbone", ["alex", "vgg", "squeeze"])
@pytest.mark.parametrize("attach_mode", ["load_backbone", "feature_extractor", "nnx_jit"])
def test_lpips_end_to_end_matches_torchvision_lpips_float64(
    backbone: LPIPSBackbone, attach_mode: str
) -> None:
    """End-to-end LPIPSMetric matches float64 lpips 0.1.4 with fixed NNX structure."""
    fixture = np.load(_VISION_FIXTURE_PATH, allow_pickle=False)
    img_a = jnp.asarray(fixture["lpips_img_a"], dtype=jnp.float32)
    img_b = jnp.asarray(fixture["lpips_img_b"], dtype=jnp.float32)
    expected = fixture[f"lpips_{backbone}_expected"]
    assert expected.dtype == np.float64

    eager = LPIPSMetric(backbone=backbone, load_backbone=True)
    if attach_mode == "feature_extractor":
        metric = LPIPSMetric(
            backbone=backbone,
            feature_extractor=load_lpips_backbone(backbone, pretrained=True),
        )
    else:
        metric = eager

    graphdef_before = nnx.graphdef(metric)

    with jax.enable_x64(True):
        metric64 = LPIPSMetric(
            backbone=backbone,
            feature_extractor=load_lpips_backbone(backbone, pretrained=True, dtype=jnp.float64),
        )
        a64 = jnp.asarray(fixture["lpips_img_a"], dtype=jnp.float64)
        b64 = jnp.asarray(fixture["lpips_img_b"], dtype=jnp.float64)
        cond = float(
            mixed_condition_number(
                lambda x, y: metric64.compute_from_images(x, y, normalize=False),
                a64,
                b64,
            )
        )

    def _eval(m: LPIPSMetric, a: jax.Array, b: jax.Array, *, normalize: bool) -> jax.Array:
        if attach_mode == "nnx_jit":
            return nnx.jit(lambda mod, x, y: mod.compute_from_images(x, y, normalize=normalize))(
                m, a, b
            )
        return m.compute_from_images(a, b, normalize=normalize)

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        got = _eval(metric, img_a, img_b, normalize=False)
        assert nnx.graphdef(metric) == graphdef_before
        assert got.shape == expected.shape
        assert got.dtype == jnp.float32
        assert_forward_error(
            got,
            expected,
            condition=cond,
            what=f"LPIPS end-to-end {backbone} ({attach_mode}) vs float64 lpips 0.1.4",
        )

        if attach_mode == "feature_extractor":
            got_eager = eager.compute_from_images(img_a, img_b, normalize=False)
            np.testing.assert_array_equal(np.asarray(got), np.asarray(got_eager))

        identical = _eval(metric, img_a, img_a, normalize=False)
        assert float(jnp.max(jnp.abs(identical))) == 0.0

        # [0, 1] inputs with normalize=True match [-1, 1] inputs.
        img_a_01 = (img_a + jnp.float32(1.0)) * jnp.float32(0.5)
        img_b_01 = (img_b + jnp.float32(1.0)) * jnp.float32(0.5)
        got_norm = _eval(metric, img_a_01, img_b_01, normalize=True)
        assert_forward_error(
            got_norm,
            expected,
            condition=cond,
            what=f"LPIPS end-to-end {backbone} ({attach_mode}) normalize=True",
        )


def test_lpips_without_extractor_raises_identical_error_eager_jit_and_nnx_jit() -> None:
    """LPIPSMetric without an extractor raises the same error eagerly, under jit, and nnx.jit."""
    img_a = jnp.zeros((1, 64, 64, 3), dtype=jnp.float32)
    img_b = jnp.zeros((1, 64, 64, 3), dtype=jnp.float32)
    metric = LPIPSMetric(backbone="squeeze")
    graphdef_before = nnx.graphdef(metric)

    with pytest.raises(RuntimeError) as exc_eager:
        metric.compute_from_images(img_a, img_b, normalize=False)

    with pytest.raises(RuntimeError) as exc_jit:
        jax.jit(lambda a, b: metric.compute_from_images(a, b, normalize=False))(img_a, img_b)

    with pytest.raises(RuntimeError) as exc_nnx_jit:
        nnx.jit(lambda m, a, b: m.compute_from_images(a, b, normalize=False))(metric, img_a, img_b)

    msg_eager = str(exc_eager.value)
    assert msg_eager == str(exc_jit.value)
    assert msg_eager == str(exc_nnx_jit.value)
    assert "load_backbone=True" in msg_eager
    assert "feature_extractor=" in msg_eager
    assert nnx.graphdef(metric) == graphdef_before


def test_lpips_squeezenet_even_spatial_ceil_mode_matches_float64() -> None:
    """SqueezeNet 1.1 ceil_mode=True max-pooling matches float64 lpips 0.1.4 on even feature maps."""
    fixture = np.load(_VISION_FIXTURE_PATH, allow_pickle=False)
    seed = int(fixture["squeeze_even_seed"])
    img_a_np = (
        np.random.default_rng(seed).uniform(-1.0, 1.0, size=(1, 66, 66, 3)).astype(np.float32)
    )
    img_b_np = (
        np.random.default_rng(seed + 1).uniform(-1.0, 1.0, size=(1, 66, 66, 3)).astype(np.float32)
    )
    assert hashlib.sha256(img_a_np.tobytes() + img_b_np.tobytes()).hexdigest() == str(
        fixture["squeeze_even_sha256"]
    )
    expected = fixture["lpips_squeeze_even_expected"]

    metric = LPIPSMetric(backbone="squeeze", load_backbone=True)
    with jax.enable_x64(True):
        metric64 = LPIPSMetric(
            backbone="squeeze",
            feature_extractor=load_lpips_backbone("squeeze", pretrained=True, dtype=jnp.float64),
        )
        cond = float(
            mixed_condition_number(
                lambda x, y: metric64.compute_from_images(x, y, normalize=False),
                jnp.asarray(img_a_np, dtype=jnp.float64),
                jnp.asarray(img_b_np, dtype=jnp.float64),
            )
        )

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        got = metric.compute_from_images(
            jnp.asarray(img_a_np, dtype=jnp.float32),
            jnp.asarray(img_b_np, dtype=jnp.float32),
            normalize=False,
        )
    assert_forward_error(
        got,
        expected,
        condition=cond,
        what="LPIPS squeeze even spatial ceil_mode=True vs float64 lpips 0.1.4",
    )
