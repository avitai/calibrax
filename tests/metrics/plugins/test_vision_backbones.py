"""Reference parity, transform, and weight-security tests for Flax NNX vision backbones (#145)."""

from __future__ import annotations

import hashlib
import struct
import zipfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics.functional.generative import frechet_feature_distance
from calibrax.metrics.plugins._vision_weights import (
    load_pytorch_zip_tensors,
    load_safetensors_numpy,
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
    images = images_u8.astype(np.float32) / np.float32(255.0)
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


def test_inception_v3_matches_torchvision_float64_pool3_logits_and_probs() -> None:
    """InceptionV3Features reproduces torchvision IMAGENET1K_V1 pool3, logits, and probs."""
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
    assert logits.shape == (2, 1000)
    assert probs.shape == (2, 1000)
    assert_forward_error(pool3_64, pool3_ref, condition=pool3_cond, what="InceptionV3 pool3 f64")
    assert_forward_error(pool3, pool3_ref, condition=pool3_cond, what="InceptionV3 pool3 f32")
    assert_forward_error(
        logits_64, logits_ref, condition=logits_cond, what="InceptionV3 logits f64"
    )
    assert_forward_error(logits, logits_ref, condition=logits_cond, what="InceptionV3 logits f32")
    assert_forward_error(probs_64, probs_ref, condition=logits_cond, what="InceptionV3 probs f64")
    assert_forward_error(probs, probs_ref, condition=logits_cond, what="InceptionV3 probs f32")
    assert np.array_equal(np.argmax(np.asarray(logits), axis=-1), np.argmax(logits_ref, axis=-1))


def test_fid_and_inception_score_raw_image_end_to_end() -> None:
    """FIDMetric and InceptionScoreMetric evaluate raw images end-to-end with InceptionV3."""
    images_np, pool3_ref, _, probs_ref = _load_inception_fixture_inputs()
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

    # Shifted images produce strictly positive FID matching frechet_feature_distance on pool3.
    shifted = jnp.clip(images * jnp.float32(0.5) + jnp.float32(0.25), 0.0, 1.0)
    fid.reset()
    fid.update(real=images, generated=shifted)
    fid_val = fid.compute()["fid"]
    expected_fid = float(
        frechet_feature_distance(
            feats,
            extractor.extract_features(shifted, resize=False, normalize=True),
        )
    )
    assert fid_val > 0.0
    assert fid_val == expected_fid
    assert pool3_ref.shape == (2, 2048)

    is_metric = InceptionScoreMetric(feature_extractor=extractor, resize=False, normalize=True)
    is_metric.update(images=images)
    got_is = is_metric.compute()["inception_score"]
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
        what="InceptionScoreMetric raw images vs float64 torchvision",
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
