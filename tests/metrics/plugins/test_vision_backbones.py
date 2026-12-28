"""Reference parity, transform, and weight-security tests for Flax NNX vision backbones (#145)."""

from __future__ import annotations

import hashlib
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics.plugins import _vision_weights
from calibrax.metrics.plugins._vision_weights import (
    ALL_VISION_WEIGHTS,
    INCEPTION_V3_WEIGHTS,
    load_pytorch_legacy_tensors,
    load_pytorch_zip_tensors,
    load_safetensors_numpy,
    load_vision_weight_tensors,
    resolve_vision_weights,
    VisionWeightSpec,
)
from calibrax.metrics.plugins.image import (
    FIDMetric,
    InceptionScoreMetric,
    LPIPS_BACKBONE_CHANNELS,
    LPIPSBackbone,
    LPIPSMetric,
    scale_lpips_images,
)
from calibrax.metrics.plugins.vision_backbones import (
    AlexNetFeatures,
    InceptionV3Features,
    load_lpips_backbone,
    SqueezeNetFeatures,
    VGG16Features,
)


_VISION_FIXTURE_PATH = Path(__file__).parent / "fixtures" / "vision_backbones_reference.npz"


def _load_inception_fixture_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Regenerate deterministic InceptionV3 test images and verify their SHA-256 digest."""
    fixture = np.load(_VISION_FIXTURE_PATH, allow_pickle=False)
    seed = int(fixture["inception_seed"])
    images_u8 = np.random.default_rng(seed).integers(0, 256, size=(2, 299, 299, 3), dtype=np.uint8)
    assert hashlib.sha256(images_u8.tobytes()).hexdigest() == str(fixture["inception_u8_sha256"])
    images = images_u8.astype(np.float64) / 255.0
    return (
        images,
        fixture["inception_pool3_expected"],
        fixture["inception_logits_expected"],
        fixture["inception_probs_expected"],
    )


@pytest.mark.parametrize("backbone", ["alex", "vgg", "squeeze"])
def test_lpips_backbones_match_torchvision_tap_means_float64(backbone: LPIPSBackbone) -> None:
    """Each pretrained LPIPS backbone reproduces float64 torchvision tap channel means."""
    fixture = np.load(_VISION_FIXTURE_PATH, allow_pickle=False)
    img_a = jnp.asarray(fixture["lpips_img_a"], dtype=jnp.float32)
    model = load_lpips_backbone(backbone, pretrained=True)
    expected_channels = LPIPS_BACKBONE_CHANNELS[backbone]

    with jax.enable_x64(True):
        model64 = load_lpips_backbone(backbone, pretrained=True, dtype=jnp.float64)
        scaled64 = scale_lpips_images(jnp.asarray(fixture["lpips_img_a"], dtype=jnp.float64))
        taps64 = model64(scaled64)
        tap_means64 = [np.asarray(jnp.mean(t, axis=(1, 2)), dtype=np.float64) for t in taps64]
        norm_conds = [
            float(
                mixed_condition_number(
                    lambda x, idx=i: jnp.linalg.norm(
                        jnp.mean(model64(x)[idx], axis=(1, 2)), axis=-1
                    ),
                    scaled64,
                )
            )
            for i in range(len(expected_channels))
        ]

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        scaled = scale_lpips_images(img_a, normalize=False)
        taps = model(scaled)
        assert len(taps) == len(expected_channels)
        for i, (tap, ch, cond) in enumerate(zip(taps, expected_channels, norm_conds, strict=True)):
            assert tap.ndim == 4
            assert tap.shape[-1] == ch
            ref_mean = fixture[f"lpips_{backbone}_tap_mean_{i}"]
            got_mean = jnp.mean(tap, axis=(1, 2))
            assert_forward_error(
                tap_means64[i],
                ref_mean,
                condition=cond,
                what=f"{backbone} tap {i} float64 vs torchvision float64",
            )
            assert_forward_error(
                got_mean,
                ref_mean,
                condition=cond,
                what=f"{backbone} tap {i} float32 vs torchvision float64",
            )


def test_inception_v3_matches_pytorch_fid_float64_pool3_logits_and_probs() -> None:
    """InceptionV3Features reproduces float64 pytorch-fid pool3, 1008 logits, and probs."""
    images_np, pool3_ref, logits_ref, probs_ref = _load_inception_fixture_inputs()
    images = jnp.asarray(images_np, dtype=jnp.float32)

    model = InceptionV3Features(pretrained=True)
    with jax.enable_x64(True):
        model64 = InceptionV3Features(pretrained=True, dtype=jnp.float64)
        img64 = jnp.asarray(images_np, dtype=jnp.float64)
        pool3_64 = np.asarray(model64.extract_features(img64, resize=False, normalize=True))
        logits_64 = np.asarray(model64.predict_logits(img64, resize=False, normalize=True))
        probs_64 = np.asarray(model64.predict_probabilities(img64, resize=False, normalize=True))
        pool3_cond = float(
            mixed_condition_number(
                lambda x: jnp.linalg.norm(
                    model64.extract_features(x, resize=False, normalize=True), axis=-1
                ),
                img64,
            )
        )
        logits_cond = float(
            mixed_condition_number(
                lambda x: jnp.linalg.norm(
                    model64.predict_logits(x, resize=False, normalize=True), axis=-1
                ),
                img64,
            )
        )

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        pool3 = model.extract_features(images, resize=False, normalize=True)
        logits = model.predict_logits(images, resize=False, normalize=True)
        probs = model.predict_probabilities(images, resize=False, normalize=True)

    assert pool3.shape == (2, 2048)
    assert logits.shape == (2, 1008)
    assert probs.shape == (2, 1008)
    assert_forward_error(pool3_64, pool3_ref, condition=pool3_cond, what="InceptionV3 pool3 f64")
    assert_forward_error(pool3, pool3_ref, condition=pool3_cond, what="InceptionV3 pool3 f32")
    assert_forward_error(
        logits_64, logits_ref, condition=logits_cond, what="InceptionV3 logits f64"
    )
    assert_forward_error(logits, logits_ref, condition=logits_cond, what="InceptionV3 logits f32")
    assert_forward_error(probs_64, probs_ref, condition=logits_cond, what="InceptionV3 probs f64")
    assert_forward_error(probs, probs_ref, condition=logits_cond, what="InceptionV3 probs f32")
    assert np.array_equal(np.argmax(np.asarray(logits), axis=-1), np.argmax(logits_ref, axis=-1))


def test_inception_v3_non299_resize_matches_pytorch_fid_float64() -> None:
    """Bilinear resize (antialias=False) matches pytorch-fid F.interpolate(align_corners=False)."""
    fixture = np.load(_VISION_FIXTURE_PATH, allow_pickle=False)
    seed = int(fixture["inception_non299_seed"])
    u8 = np.random.default_rng(seed).integers(0, 256, size=(2, 128, 160, 3), dtype=np.uint8)
    assert hashlib.sha256(u8.tobytes()).hexdigest() == str(fixture["inception_non299_u8_sha256"])
    img_np = u8.astype(np.float64) / 255.0
    pool3_ref = fixture["inception_non299_pool3_expected"]

    model = InceptionV3Features(pretrained=True)
    with jax.enable_x64(True):
        model64 = InceptionV3Features(pretrained=True, dtype=jnp.float64)
        img64 = jnp.asarray(img_np, dtype=jnp.float64)
        pool3_64 = np.asarray(model64.extract_features(img64, resize=True, normalize=True))
        cond = float(
            mixed_condition_number(
                lambda x: jnp.linalg.norm(
                    model64.extract_features(x, resize=True, normalize=True), axis=-1
                ),
                img64,
            )
        )

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        pool3_32 = model.extract_features(
            jnp.asarray(img_np, dtype=jnp.float32), resize=True, normalize=True
        )

    assert_forward_error(pool3_64, pool3_ref, condition=cond, what="non-299 resized pool3 f64")
    assert_forward_error(pool3_32, pool3_ref, condition=cond, what="non-299 resized pool3 f32")


def test_inception_v3_downsample_resize_matches_pytorch_fid_and_rejects_antialias_true() -> None:
    """Downsampling (>299 px) matches pytorch-fid antialias=False and rejects antialias=True."""
    fixture = np.load(_VISION_FIXTURE_PATH, allow_pickle=False)
    seed = int(fixture["inception_downsample_seed"])
    u8 = np.random.default_rng(seed).integers(0, 256, size=(2, 384, 512, 3), dtype=np.uint8)
    assert hashlib.sha256(u8.tobytes()).hexdigest() == str(
        fixture["inception_downsample_u8_sha256"]
    )
    img_np = u8.astype(np.float64) / 255.0
    pool3_ref = fixture["inception_downsample_pool3_expected"]

    model = InceptionV3Features(pretrained=True)
    with jax.enable_x64(True):
        model64 = InceptionV3Features(pretrained=True, dtype=jnp.float64)
        img64 = jnp.asarray(img_np, dtype=jnp.float64)
        pool3_64 = np.asarray(model64.extract_features(img64, resize=True, normalize=True))
        cond = float(
            mixed_condition_number(
                lambda x: jnp.linalg.norm(
                    model64.extract_features(x, resize=True, normalize=True), axis=-1
                ),
                img64,
            )
        )
        aa_img64 = jax.image.resize(img64, (2, 299, 299, 3), method="bilinear", antialias=True)
        pool3_aa_64 = np.asarray(model64.extract_features(aa_img64, resize=False, normalize=True))

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        img32 = jnp.asarray(img_np, dtype=jnp.float32)
        pool3_32 = model.extract_features(img32, resize=True, normalize=True)
        aa_img32 = jax.image.resize(img32, (2, 299, 299, 3), method="bilinear", antialias=True)
        pool3_aa_32 = model.extract_features(aa_img32, resize=False, normalize=True)

    assert_forward_error(pool3_64, pool3_ref, condition=cond, what="384x512 resized pool3 f64")
    assert_forward_error(pool3_32, pool3_ref, condition=cond, what="384x512 resized pool3 f32")

    # Positive control: antialias=True diverges from pytorch-fid when downsampling >299 px.
    with pytest.raises(AssertionError):
        assert_forward_error(
            pool3_aa_64, pool3_ref, condition=cond, what="384x512 antialias=True pool3 f64"
        )
    with pytest.raises(AssertionError):
        assert_forward_error(
            pool3_aa_32, pool3_ref, condition=cond, what="384x512 antialias=True pool3 f32"
        )


def test_fid_raw_image_end_to_end_matches_pytorch_fid() -> None:
    """FIDMetric matches pytorch-fid calculate_frechet_distance on raw images."""
    fixture = np.load(_VISION_FIXTURE_PATH, allow_pickle=False)
    images_np, pool3_ref, _, _ = _load_inception_fixture_inputs()
    images = jnp.asarray(images_np, dtype=jnp.float32)
    extractor = InceptionV3Features(pretrained=True)

    fid = FIDMetric(feature_extractor=extractor, resize=False, normalize=True)
    fid.update(real=images, generated=images)
    fid_same = fid.compute()["fid"]
    # Identical feature matrices have zero mean difference and identical covariances;
    # Frechet distance is zero up to float32 eigendecomposition roundoff scaled by tr(cov).
    feats = extractor.extract_features(images, resize=False, normalize=True)
    cov_trace = float(jnp.trace(jnp.cov(feats, rowvar=False)))
    assert abs(fid_same) <= 30.0 * float(np.finfo(np.float32).eps) * max(cov_trace, 1.0)
    assert pool3_ref.shape == (2, 2048)

    # End-to-end FID against float64 pytorch-fid calculate_frechet_distance on two fixed sets.
    u8_a = np.random.default_rng(int(fixture["inception_fid_seed_a"])).integers(
        0, 256, size=(4, 128, 128, 3), dtype=np.uint8
    )
    u8_b = np.random.default_rng(int(fixture["inception_fid_seed_b"])).integers(
        0, 256, size=(4, 128, 128, 3), dtype=np.uint8
    )
    assert hashlib.sha256(u8_a.tobytes()).hexdigest() == str(fixture["inception_fid_u8_a_sha256"])
    assert hashlib.sha256(u8_b.tobytes()).hexdigest() == str(fixture["inception_fid_u8_b_sha256"])
    set_a_f64 = u8_a.astype(np.float64) / 255.0
    set_b_f64 = np.clip(u8_b.astype(np.float64) / 255.0 * 0.6 + 0.3, 0.0, 1.0)
    fid_ref_pytorch_fid = float(fixture["inception_fid_expected"])
    fid_ref_factored = float(fixture["inception_fid_factored_expected"])

    with jax.enable_x64(True):
        # Constant (3, 4) Helmert basis H satisfying H @ 1 = 0 and H.T @ H = I_4 - 11^T/4,
        # so (H @ F).T @ (H @ F) == (F - mean(F)).T @ (F - mean(F)) with full-rank (3, 3) Gram SVD.
        helmert = jnp.asarray(
            [
                [1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0), 0.0, 0.0],
                [1.0 / np.sqrt(6.0), 1.0 / np.sqrt(6.0), -2.0 / np.sqrt(6.0), 0.0],
                [
                    1.0 / np.sqrt(12.0),
                    1.0 / np.sqrt(12.0),
                    1.0 / np.sqrt(12.0),
                    -3.0 / np.sqrt(12.0),
                ],
            ],
            dtype=jnp.float64,
        )

        def _fid_f64(a: jax.Array, b: jax.Array) -> jax.Array:
            fa = extractor64.extract_features(a, resize=True, normalize=True)
            fb = extractor64.extract_features(b, resize=True, normalize=True)
            ma, mb = jnp.mean(fa, axis=0), jnp.mean(fb, axis=0)
            ya, yb = helmert @ fa, helmert @ fb
            dof_a = jnp.asarray(float(fa.shape[0] - 1), dtype=jnp.float64)
            dof_b = jnp.asarray(float(fb.shape[0] - 1), dtype=jnp.float64)
            cross = jnp.sum(jnp.linalg.svd(ya @ yb.T, compute_uv=False))
            return (
                jnp.sum((ma - mb) ** 2)
                + jnp.sum(ya**2) / dof_a
                + jnp.sum(yb**2) / dof_b
                - jnp.asarray(2.0, dtype=jnp.float64) * cross / jnp.sqrt(dof_a * dof_b)
            )

        extractor64 = InceptionV3Features(pretrained=True, dtype=jnp.float64)
        a64 = jnp.asarray(set_a_f64, dtype=jnp.float64)
        b64 = jnp.asarray(set_b_f64, dtype=jnp.float64)
        fid64_val = float(_fid_f64(a64, b64))
        fid_cond = float(mixed_condition_number(_fid_f64, a64, b64))

    fid_e2e = FIDMetric(feature_extractor=extractor, resize=True, normalize=True)
    fid_e2e.update(
        real=jnp.asarray(set_a_f64, dtype=jnp.float32),
        generated=jnp.asarray(set_b_f64, dtype=jnp.float32),
    )
    fid32_val = fid_e2e.compute()["fid"]
    fid_loaded = FIDMetric(load_backbone=True, resize=True, normalize=True)
    fid_loaded.update(
        real=jnp.asarray(set_a_f64, dtype=jnp.float32),
        generated=jnp.asarray(set_b_f64, dtype=jnp.float32),
    )
    assert fid_loaded.compute()["fid"] == fid32_val
    # Compare float64 factored FID against the exact float64 factored FID of pytorch-fid's
    # pool3 features (pytorch-fid's scipy.linalg.sqrtm on rank-3 2048x2048 covariances adds
    # ~1.45e-5 O(sqrt(u_f64)) noise from the 2045 zero eigenvalues), and compare float32
    # FIDMetric directly against both references under the derived float32 forward bound.
    assert_forward_error(
        np.float64(fid64_val),
        np.float64(fid_ref_factored),
        condition=fid_cond,
        what="FIDMetric raw images f64 vs factored pytorch-fid",
    )
    assert_forward_error(
        jnp.asarray(fid32_val, dtype=jnp.float32),
        np.float64(fid_ref_factored),
        condition=fid_cond,
        what="FIDMetric raw images f32 vs factored pytorch-fid",
    )
    assert_forward_error(
        jnp.asarray(fid32_val, dtype=jnp.float32),
        np.float64(fid_ref_pytorch_fid),
        condition=fid_cond,
        what="FIDMetric raw images f32 vs pytorch-fid calculate_frechet_distance",
    )


def test_inception_score_raw_image_end_to_end_matches_pytorch_fid() -> None:
    """InceptionScoreMetric evaluates raw images via 1008-class fid_inception_v3."""
    images_np, _, _, probs_ref = _load_inception_fixture_inputs()
    images = jnp.asarray(images_np, dtype=jnp.float32)
    extractor = InceptionV3Features(pretrained=True)
    is_metric = InceptionScoreMetric(feature_extractor=extractor, resize=False, normalize=True)
    is_metric.update(images=images)
    got_is = is_metric.compute()["inception_score"]
    is_loaded = InceptionScoreMetric(load_backbone=True, resize=False, normalize=True)
    is_loaded.update(images=images)
    assert is_loaded.compute()["inception_score"] == got_is
    with jax.enable_x64(True):

        def _is_f64(probs: jax.Array) -> jax.Array:
            safe = jnp.maximum(probs, jnp.asarray(1e-12, dtype=jnp.float64))
            marginal = jnp.maximum(
                jnp.mean(probs, axis=0, keepdims=True), jnp.asarray(1e-12, dtype=jnp.float64)
            )
            kl = jnp.sum(safe * (jnp.log(safe) - jnp.log(marginal)), axis=-1)
            return jnp.exp(jnp.mean(kl))

        probs64 = jnp.asarray(probs_ref, dtype=jnp.float64)
        expected_is = float(_is_f64(probs64))
        is_cond = float(mixed_condition_number(_is_f64, probs64))
    assert_forward_error(
        jnp.asarray(got_is, dtype=jnp.float32),
        np.float64(expected_is),
        condition=is_cond,
        what="InceptionScoreMetric raw images vs float64 pytorch-fid",
    )


@pytest.mark.parametrize(
    ("cls", "shape"),
    [
        (AlexNetFeatures, (2, 64, 64, 3)),
        (VGG16Features, (2, 32, 32, 3)),
        (SqueezeNetFeatures, (2, 32, 32, 3)),
        (InceptionV3Features, (2, 75, 75, 3)),
    ],
)
def test_vision_backbones_compose_under_jit_vmap_grad_and_nnx_jit(
    cls: type[AlexNetFeatures]
    | type[VGG16Features]
    | type[SqueezeNetFeatures]
    | type[InceptionV3Features],
    shape: tuple[int, int, int, int],
) -> None:
    """All four vision backbones compose under jit, vmap, grad, and nnx.jit in strict mode."""
    model = cls(pretrained=False, rngs=nnx.Rngs(0))
    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.uniform(-1.0, 1.0, size=shape), dtype=jnp.float32)

    def _scalar_out(
        m: AlexNetFeatures | VGG16Features | SqueezeNetFeatures | InceptionV3Features,
        inp: jax.Array,
    ) -> jax.Array:
        if isinstance(m, InceptionV3Features):
            feats = m.extract_features(inp, resize=False, normalize=False)
            return jnp.sum(feats)
        taps = m(inp)
        return jnp.sum(jnp.stack([jnp.sum(t) for t in taps]))

    @nnx.jit
    def _nnx_jitted(
        m: AlexNetFeatures | VGG16Features | SqueezeNetFeatures | InceptionV3Features,
        inp: jax.Array,
    ) -> jax.Array:
        return _scalar_out(m, inp)

    with jax.enable_x64(True):
        model64 = cls(
            pretrained=False, rngs=nnx.Rngs(0), dtype=jnp.float64, param_dtype=jnp.float64
        )
        nnx.update(
            model64,
            jax.tree.map(
                lambda a: a.astype(jnp.float64) if jnp.issubdtype(a.dtype, jnp.floating) else a,
                nnx.state(model),
            ),
        )
        x64 = jnp.asarray(x, dtype=jnp.float64)
        ref64 = np.asarray(_scalar_out(model64, x64), dtype=np.float64)
        cond = float(mixed_condition_number(lambda inp: _scalar_out(model64, inp), x64))

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        eager = _scalar_out(model, x)
        jitted = jax.jit(lambda inp: _scalar_out(model, inp))(x)
        nnx_jitted = _nnx_jitted(model, x)
        vmapped = jax.vmap(lambda single: _scalar_out(model, single))(x)
        grad_x = jax.grad(lambda inp: _scalar_out(model, inp))(x)

        assert bool(jnp.isfinite(eager))
        assert_forward_error(eager, ref64, condition=cond, what=f"{cls.__name__} eager vs f64")
        assert_forward_error(jitted, ref64, condition=cond, what=f"{cls.__name__} jit vs f64")
        assert_forward_error(
            nnx_jitted, ref64, condition=cond, what=f"{cls.__name__} nnx.jit vs f64"
        )
        assert_forward_error(
            jnp.sum(vmapped), ref64, condition=cond, what=f"{cls.__name__} vmap vs f64"
        )
        assert grad_x.shape == x.shape
        assert bool(jnp.all(jnp.isfinite(grad_x)))


def test_lpips_end_to_end_transforms_jit_vmap_grad_and_nnx_jit() -> None:
    """End-to-end LPIPSMetric.compute_from_images composes under jit, vmap, grad, and nnx.jit."""
    backbone = AlexNetFeatures(pretrained=False, rngs=nnx.Rngs(0))
    metric = LPIPSMetric(backbone="alex", pretrained=True, feature_extractor=backbone)
    rng = np.random.default_rng(9)
    img_a = jnp.asarray(rng.uniform(-1.0, 1.0, size=(2, 64, 64, 3)), dtype=jnp.float32)
    img_b = jnp.asarray(rng.uniform(-1.0, 1.0, size=(2, 64, 64, 3)), dtype=jnp.float32)

    @nnx.jit
    def _nnx_eval(m: LPIPSMetric, a: jax.Array, b: jax.Array) -> jax.Array:
        return m.compute_from_images(a, b)

    with jax.enable_x64(True):
        backbone64 = AlexNetFeatures(
            pretrained=False, rngs=nnx.Rngs(0), dtype=jnp.float64, param_dtype=jnp.float64
        )
        nnx.update(
            backbone64,
            jax.tree.map(
                lambda a: a.astype(jnp.float64) if jnp.issubdtype(a.dtype, jnp.floating) else a,
                nnx.state(backbone),
            ),
        )
        metric64 = LPIPSMetric(backbone="alex", pretrained=True, feature_extractor=backbone64)
        a64 = jnp.asarray(img_a, dtype=jnp.float64)
        b64 = jnp.asarray(img_b, dtype=jnp.float64)
        ref64 = np.asarray(metric64.compute_from_images(a64, b64), dtype=np.float64)
        cond = float(mixed_condition_number(metric64.compute_from_images, a64, b64))

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        eager = metric.compute_from_images(img_a, img_b)
        jitted = jax.jit(metric.compute_from_images)(img_a, img_b)
        nnx_jitted = _nnx_eval(metric, img_a, img_b)
        vmapped = jax.vmap(metric.compute_from_images)(img_a, img_b)
        grad_a = jax.grad(lambda a: jnp.sum(metric.compute_from_images(a, img_b)))(img_a)

        assert eager.shape == (2,)
        assert_forward_error(eager, ref64, condition=cond, what="LPIPS end-to-end eager vs f64")
        assert_forward_error(jitted, ref64, condition=cond, what="LPIPS end-to-end jit vs f64")
        assert_forward_error(
            nnx_jitted, ref64, condition=cond, what="LPIPS end-to-end nnx.jit vs f64"
        )
        assert_forward_error(vmapped, ref64, condition=cond, what="LPIPS end-to-end vmap vs f64")
        assert grad_a.shape == img_a.shape
        assert bool(jnp.all(jnp.isfinite(grad_a)))


def test_vision_weight_loaders_enforce_sha256_https_and_zero_pickle(tmp_path: Path) -> None:
    """Weight loader verifies SHA-256, rejects non-HTTPS URLs, and blocks disallowed opcodes."""
    # 1. Valid safetensors round-trip.
    arr = np.array([[1.0, -2.5], [3.25, 0.0]], dtype=np.float32)
    header = b'{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}'
    st_path = tmp_path / "ok.safetensors"
    st_path.write_bytes(struct.pack("<Q", len(header)) + header + arr.tobytes())
    loaded = load_safetensors_numpy(st_path)
    assert np.array_equal(loaded["w"], arr)

    # 2. Corrupted safetensors header length rejected.
    bad_st = tmp_path / "bad.safetensors"
    bad_st.write_bytes(struct.pack("<Q", 999999) + b"{}")
    with pytest.raises(ValueError, match="header"):
        load_safetensors_numpy(bad_st)

    # 3. Disallowed global opcode in PyTorch zip checkpoint rejected without executing code.
    malicious_zip = tmp_path / "malicious.pth"
    # Pickle bytecode for: os.system("echo pwn") (GLOBAL 'os' 'system', SHORT_BINUNICODE, TUPLE1, REDUCE, STOP)
    payload = b"\x80\x02cos\nsystem\nX\x08\x00\x00\x00echo pwn\x85R."
    with zipfile.ZipFile(malicious_zip, "w") as zf:
        zf.writestr("archive/data.pkl", payload)
    with pytest.raises(ValueError, match="Disallowed pickle global"):
        load_pytorch_zip_tensors(malicious_zip)

    # 4. SHA-256 mismatch on explicit weights_path rejected.
    spec = VisionWeightSpec(
        name="test_weights",
        url="https://example.invalid/weights.safetensors",
        filename="ok.safetensors",
        sha256="0" * 64,
        format="safetensors",
        license_id="MIT",
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_vision_weights(spec, weights_path=st_path)

    # 5. Non-HTTPS URL rejected.
    http_spec = VisionWeightSpec(
        name="http_weights",
        url="http://example.invalid/weights.safetensors",
        filename="missing.safetensors",
        sha256="0" * 64,
        format="safetensors",
        license_id="MIT",
    )
    with pytest.raises(ValueError, match="HTTPS"):
        resolve_vision_weights(http_spec, cache_dir=tmp_path)

    # 6. ALL_VISION_WEIGHTS enumerates every module-level VisionWeightSpec for CI prefetch.
    defined_specs = {
        value for value in vars(_vision_weights).values() if isinstance(value, VisionWeightSpec)
    }
    assert set(ALL_VISION_WEIGHTS) == defined_specs
    assert len(ALL_VISION_WEIGHTS) == len(defined_specs)


def _encode_binunicode(text: str) -> bytes:
    encoded = text.encode("utf-8")
    return b"X" + struct.pack("<I", len(encoded)) + encoded


def _build_synthetic_legacy_checkpoint(
    *,
    magic: int = 119547037146038801333356,
    protocol_version: int = 1001,
    state_dict_stream: bytes | None = None,
) -> bytes:
    """Build a minimal PyTorch legacy non-ZIP checkpoint with a transposed f32 and scalar i64."""
    magic_bytes = magic.to_bytes((magic.bit_length() + 8) // 8, "little", signed=True)
    stream0 = b"\x80\x02\x8a" + bytes([len(magic_bytes)]) + magic_bytes + b"."
    stream1 = b"\x80\x02M" + struct.pack("<H", protocol_version) + b"."
    stream2 = (
        b"\x80\x02}("
        + _encode_binunicode("protocol_version")
        + b"M"
        + struct.pack("<H", protocol_version)
        + _encode_binunicode("little_endian")
        + b"\x88u."
    )
    if state_dict_stream is None:
        # Two tensors:
        # - "w": shape (2, 3), stride (1, 2) (non-contiguous transposed layout), FloatStorage(6)
        # - "n": shape (), stride (), LongStorage(1)
        state_dict_stream = (
            b"\x80\x02}("
            + _encode_binunicode("w")
            + b"ctorch._utils\n_rebuild_tensor_v2\n(("
            + _encode_binunicode("storage")
            + b"ctorch\nFloatStorage\n"
            + _encode_binunicode("s0")
            + _encode_binunicode("cpu")
            + b"K\x06NtQ"
            + b"K\x00"
            + b"K\x02K\x03\x86"
            + b"K\x01K\x02\x86"
            + b"\x89NtR"
            + _encode_binunicode("n")
            + b"ctorch._utils\n_rebuild_tensor_v2\n(("
            + _encode_binunicode("storage")
            + b"ctorch\nLongStorage\n"
            + _encode_binunicode("s1")
            + _encode_binunicode("cpu")
            + b"K\x01NtQ"
            + b"K\x00"
            + b")"
            + b")"
            + b"\x89NtR"
            + b"u."
        )
    stream4 = b"\x80\x02](" + _encode_binunicode("s0") + _encode_binunicode("s1") + b"e."
    raw_f32 = np.array([1.0, 4.0, 2.0, 5.0, 3.0, 6.0], dtype=np.float32).tobytes()
    raw_i64 = np.array([42], dtype=np.int64).tobytes()
    tail = struct.pack("<q", 6) + raw_f32 + struct.pack("<q", 1) + raw_i64
    return stream0 + stream1 + stream2 + state_dict_stream + stream4 + tail


def test_pytorch_legacy_reader_handles_strided_tensors_and_rejects_disallowed_globals(
    tmp_path: Path,
) -> None:
    """Legacy PyTorch reader reconstructs strided/scalar tensors and blocks disallowed globals."""
    valid_path = tmp_path / "valid_legacy.pth"
    valid_path.write_bytes(_build_synthetic_legacy_checkpoint())
    loaded = load_pytorch_legacy_tensors(valid_path)
    expected_w = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    assert set(loaded.keys()) == {"w", "n"}
    assert loaded["w"].flags.c_contiguous
    assert np.array_equal(loaded["w"], expected_w)
    assert loaded["n"].shape == ()
    assert loaded["n"].dtype == np.int64
    assert int(loaded["n"]) == 42

    # Disallowed pickle global in state_dict stream rejected without executing code.
    malicious_stream = b"\x80\x02cos\nsystem\nX\x08\x00\x00\x00echo pwn\x85R."
    malicious_path = tmp_path / "malicious_legacy.pth"
    malicious_path.write_bytes(
        _build_synthetic_legacy_checkpoint(state_dict_stream=malicious_stream)
    )
    with pytest.raises(ValueError, match="Disallowed pickle global"):
        load_pytorch_legacy_tensors(malicious_path)

    # Disallowed pickle global in header stream rejected without executing code.
    header_malicious = tmp_path / "malicious_header.pth"
    header_malicious.write_bytes(malicious_stream)
    with pytest.raises(ValueError, match="Disallowed pickle global"):
        load_pytorch_legacy_tensors(header_malicious)

    # Corrupt magic number and unsupported protocol version rejected.
    bad_magic = tmp_path / "bad_magic.pth"
    bad_magic.write_bytes(_build_synthetic_legacy_checkpoint(magic=12345))
    with pytest.raises(ValueError, match="magic"):
        load_pytorch_legacy_tensors(bad_magic)

    bad_proto = tmp_path / "bad_proto.pth"
    bad_proto.write_bytes(_build_synthetic_legacy_checkpoint(protocol_version=999))
    with pytest.raises(ValueError, match="protocol version"):
        load_pytorch_legacy_tensors(bad_proto)


def test_inception_v3_upstream_legacy_weights_match_all_566_reference_tensors_bit_exact() -> None:
    """Upstream pytorch-fid legacy checkpoint reproduces all 566 reference tensors bit-exact."""
    assert INCEPTION_V3_WEIGHTS.url == (
        "https://github.com/mseitzer/pytorch-fid/releases/download/"
        "fid_weights/pt_inception-2015-12-05-6726825d.pth"
    )
    assert INCEPTION_V3_WEIGHTS.format == "pytorch_legacy"
    assert (
        INCEPTION_V3_WEIGHTS.sha256
        == "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
    )

    tensors = load_vision_weight_tensors(INCEPTION_V3_WEIGHTS)
    fixture = np.load(_VISION_FIXTURE_PATH, allow_pickle=False)
    expected_names = [str(name) for name in fixture["inception_tensor_names"]]
    expected_digests = [str(digest) for digest in fixture["inception_tensor_digests"]]
    assert len(expected_names) == 566
    assert sorted(tensors.keys()) == expected_names
    for name, expected_digest in zip(expected_names, expected_digests, strict=True):
        arr = tensors[name]
        assert arr.flags.c_contiguous
        actual_digest = hashlib.sha256(
            f"{arr.dtype.str}:{arr.shape}:".encode() + arr.tobytes()
        ).hexdigest()
        assert actual_digest == expected_digest, f"Bit mismatch for tensor {name!r}"


def test_importing_without_pooch_names_the_extra() -> None:
    """Importing _vision_weights without pooch raises ImportError naming calibrax[vision]."""
    code = (
        "import sys; sys.modules['pooch'] = None\n"
        "try:\n"
        "    import calibrax.metrics.plugins._vision_weights\n"
        "except ImportError as exc:\n"
        "    print(exc)\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "calibrax[vision]" in result.stdout
