"""Image quality metrics with pretrained Flax NNX vision backbones.

Tier 1: FIDMetric (InceptionV3), InceptionScoreMetric (InceptionV3)
Tier 2: LPIPSMetric (AlexNet / VGG16 / SqueezeNet 1.1 with v0.1 calibration weights)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib import resources
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.typing import ArrayLike
from substrax.math import pow2_divisor, safe_norm, working_float_dtype

from calibrax.metrics._utils import _FEATURE_MATRIX_NDIM
from calibrax.metrics.functional.generative import frechet_feature_distance, inception_score
from calibrax.metrics.plugins.vision_backbones import (
    AlexNetFeatures,
    InceptionV3Features,
    load_lpips_backbone,
    SqueezeNetFeatures,
    VGG16Features,
)
from calibrax.metrics.stateful._base import FrozenBackboneMetric, LearnedMetric


LPIPSBackbone = Literal["alex", "vgg", "squeeze"]

LPIPS_BACKBONE_CHANNELS: dict[LPIPSBackbone, tuple[int, ...]] = {
    "alex": (64, 192, 384, 256, 256),
    "vgg": (64, 128, 256, 512, 512),
    "squeeze": (64, 128, 256, 384, 384, 512, 512),
}

_LPIPS_SCALING_SHIFT: tuple[float, float, float] = (-0.030, -0.088, -0.188)
_LPIPS_SCALING_SCALE: tuple[float, float, float] = (0.458, 0.448, 0.450)
_LPIPS_FEATURE_MIN_NDIM = 3
_LPIPS_FEATURE_MAX_NDIM = 4
_LPIPS_RGB_CHANNELS = 3


def scale_lpips_images(images: ArrayLike, *, normalize: bool = False) -> jax.Array:
    """Apply the LPIPS v0.1 input scaling layer before backbone feature extraction.

    Matches ``ScalingLayer`` in Zhang et al. (CVPR 2018, ``lpips`` 0.1.4):
    ``(x - shift) / scale`` with ``shift = (-0.030, -0.088, -0.188)`` and
    ``scale = (0.458, 0.448, 0.450)`` on channels-last RGB images in ``[-1, 1]``.

    Args:
        images: Channels-last RGB image array of shape ``(..., 3)``.
        normalize: If ``True``, map inputs from ``[0, 1]`` to ``[-1, 1]`` via
            ``2 * images - 1`` before applying the v0.1 shift and scale.

    Returns:
        Scaled image array with the same shape and floating dtype as ``images``.

    Raises:
        ValueError: If the trailing dimension of ``images`` is not 3.
    """
    arr = jnp.asarray(images)
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        arr = arr.astype(jnp.float32)
    if arr.ndim == 0 or arr.shape[-1] != _LPIPS_RGB_CHANNELS:
        raise ValueError(f"Expected channels-last RGB images with shape (..., 3), got {arr.shape}.")
    if normalize:
        two = jnp.asarray(2.0, dtype=arr.dtype)
        one = jnp.asarray(1.0, dtype=arr.dtype)
        arr = two * arr - one
    shift = jnp.asarray(_LPIPS_SCALING_SHIFT, dtype=arr.dtype)
    scale = jnp.asarray(_LPIPS_SCALING_SCALE, dtype=arr.dtype)
    return (arr - shift) / scale


def _resolve_lpips_channels(
    backbone: LPIPSBackbone | None,
    feature_channels: tuple[int, ...] | None,
    *,
    pretrained: bool,
) -> tuple[int, ...]:
    """Validate backbone/channel arguments and return per-layer channel counts."""
    if backbone is not None and backbone not in LPIPS_BACKBONE_CHANNELS:
        supported = ", ".join(sorted(LPIPS_BACKBONE_CHANNELS))
        raise ValueError(f"Unknown LPIPS backbone {backbone!r}; expected one of: {supported}.")
    if pretrained:
        if backbone is None:
            raise ValueError(
                "pretrained=True requires a named backbone ('alex', 'vgg', 'squeeze')."
            )
        expected = LPIPS_BACKBONE_CHANNELS[backbone]
        if feature_channels is not None and tuple(feature_channels) != expected:
            raise ValueError(
                f"feature_channels={feature_channels} does not match pretrained backbone "
                f"{backbone!r} channels {expected}."
            )
        return expected
    if feature_channels is not None:
        channels = tuple(feature_channels)
        if not channels or any(ch <= 0 for ch in channels):
            raise ValueError(f"feature_channels must be non-empty positive ints, got {channels}.")
        return channels
    if backbone is not None:
        return LPIPS_BACKBONE_CHANNELS[backbone]
    raise ValueError("Specify backbone or feature_channels when pretrained=False.")


def _load_pretrained_lpips_weights(backbone: LPIPSBackbone) -> tuple[np.ndarray, ...]:
    """Load converted v0.1 calibration weights for ``backbone`` from package data."""
    resource = resources.files("calibrax.metrics.plugins._lpips_weights").joinpath(
        f"{backbone}_v0.1.npz"
    )
    channels = LPIPS_BACKBONE_CHANNELS[backbone]
    with resources.as_file(resource) as path, np.load(path, allow_pickle=False) as archive:
        return tuple(
            np.asarray(archive[f"layer_{idx}"], dtype=np.float32) for idx in range(len(channels))
        )


def _validate_lpips_feature_pair(
    feat_a: jax.Array,
    feat_b: jax.Array,
    *,
    expected_channels: int,
    layer_idx: int,
) -> None:
    """Validate rank, shape equality, and trailing channel count for one LPIPS layer."""
    if feat_a.shape != feat_b.shape:
        raise ValueError(
            f"LPIPS layer {layer_idx} feature shapes do not match: "
            f"{feat_a.shape} vs {feat_b.shape}."
        )
    if not (_LPIPS_FEATURE_MIN_NDIM <= feat_a.ndim <= _LPIPS_FEATURE_MAX_NDIM):
        raise ValueError(
            f"LPIPS layer {layer_idx} features must be 3D (H, W, C) or 4D (B, H, W, C), "
            f"got shape {feat_a.shape}."
        )
    if feat_a.shape[-1] != expected_channels:
        raise ValueError(
            f"LPIPS layer {layer_idx} expected {expected_channels} channels, "
            f"got {feat_a.shape[-1]}."
        )


# Feature inputs are (samples, features); anything deeper is raw images.


def _extract_inception_features(
    extractor: InceptionV3Features | Callable[[jax.Array], jax.Array],
    images: jax.Array,
    *,
    resize: bool,
    normalize: bool,
) -> jax.Array:
    """Run an InceptionV3 extractor or custom callable on raw images."""
    if isinstance(extractor, InceptionV3Features):
        return extractor.extract_features(images, resize=resize, normalize=normalize)
    return jnp.asarray(extractor(images))


def _extract_inception_probabilities(
    extractor: InceptionV3Features | Callable[[jax.Array], jax.Array],
    images: jax.Array,
    *,
    resize: bool,
    normalize: bool,
) -> jax.Array:
    """Run an InceptionV3 classifier or custom callable to obtain class probabilities."""
    if isinstance(extractor, InceptionV3Features):
        return extractor.predict_probabilities(images, resize=resize, normalize=normalize)
    return jnp.asarray(extractor(images))


def _resolve_feature_extractor[T](
    metric_name: str,
    *,
    feature_extractor: T | None,
    load_backbone: bool,
    weights_path: str | Path | None,
    load_fn: Callable[[], T],
) -> T | None:
    """Validate extractor constructor arguments and resolve the configured backbone."""
    if load_backbone and feature_extractor is not None:
        raise ValueError(
            f"{metric_name} cannot accept both load_backbone=True and feature_extractor=..."
        )
    if weights_path is not None and not load_backbone:
        raise ValueError(f"{metric_name} requires load_backbone=True when weights_path is given.")
    if feature_extractor is not None:
        return feature_extractor
    if load_backbone:
        return load_fn()
    return None


def _require_feature_extractor[T](metric_name: str, extractor: T | None) -> T:
    """Return the configured feature extractor or raise if none was attached at construction."""
    if extractor is None:
        raise RuntimeError(
            f"{metric_name} requires a feature extractor for raw images; pass "
            "load_backbone=True or feature_extractor=... at construction."
        )
    return extractor


class FIDMetric(FrozenBackboneMetric[dict[str, jax.Array]]):
    """Frechet Inception Distance using TensorFlow 2015-12-05 InceptionV3 features.

    Accumulates real and generated feature batches, then computes the
    Fréchet distance between the Gaussians fitted to them through
    ``generative.frechet_feature_distance``. Accepts either 2D pre-extracted
    feature matrices ``(N, D)`` or 4D channels-last RGB images ``(N, H, W, 3)``
    extracted through :class:`InceptionV3Features` (matching ``pytorch-fid``
    ``fid_inception_v3`` and bilinear resizing with ``antialias=False``, so
    scores are comparable with ``pytorch-fid`` and differ from ``clean-fid``
    antialiased resizing; Parmar et al., CVPR 2022).

    FID = |mu_r - mu_g|^2 + Tr(Sigma_r + Sigma_g - 2(Sigma_r Sigma_g)^0.5)

    Lower is better. FID = 0 means identical distributions.

    Examples:
        >>> fid = FIDMetric()
        >>> fid.update(real=real_features, generated=gen_features)
        >>> result = fid.compute()  # {"fid": 12.5}
    """

    def __init__(  # noqa: DOC502  # raised by _resolve_feature_extractor
        self,
        *,
        feature_dim: int = 2048,
        feature_extractor: InceptionV3Features | Callable[[jax.Array], jax.Array] | None = None,
        load_backbone: bool = False,
        resize: bool = True,
        normalize: bool = True,
        weights_path: str | Path | None = None,
    ) -> None:
        """Initialize FID metric.

        Args:
            feature_dim: Expected dimensionality of features.
            feature_extractor: Optional feature extractor for raw 4D image inputs.
            load_backbone: If ``True`` and ``feature_extractor`` is ``None``,
                load a pretrained :class:`InceptionV3Features` backbone at
                construction for raw 4D image evaluation. Default ``False``
                keeps pre-extracted feature evaluation lightweight.
            resize: Resize raw images to ``(299, 299)`` using bilinear interpolation
                with ``antialias=False`` (matching ``pytorch-fid``
                ``F.interpolate(..., mode="bilinear", align_corners=False)``;
                results differ from ``clean-fid`` antialiased resizing,
                Parmar et al., CVPR 2022).
            normalize: Map raw images from ``[0, 1]`` to ``[-1, 1]`` before InceptionV3.
            weights_path: Optional local InceptionV3 checkpoint path for offline use
                when ``load_backbone=True``.

        Raises:
            ValueError: If ``load_backbone=True`` is combined with ``feature_extractor``,
                or ``weights_path`` is supplied without ``load_backbone=True``.
        """
        super().__init__(name="fid")
        self._feature_dim = feature_dim
        self._feature_extractor: InceptionV3Features | Callable[[jax.Array], jax.Array] | None = (
            _resolve_feature_extractor(
                "FIDMetric",
                feature_extractor=feature_extractor,
                load_backbone=load_backbone,
                weights_path=weights_path,
                load_fn=lambda: InceptionV3Features(pretrained=True, weights_path=weights_path),
            )
        )
        self._resize = resize
        self._normalize = normalize
        self._real_features: list[jax.Array] = []
        self._gen_features: list[jax.Array] = []

    def reset(self) -> None:
        """Reset accumulated features."""
        self._real_features = []
        self._gen_features = []

    def _extract_features(self, **kwargs: ArrayLike) -> dict[str, jax.Array]:  # noqa: DOC502  # raised by _require_feature_extractor
        """Extract or pass through features.

        Accepts either 4D raw channels-last RGB images (using the extractor
        configured at construction) or 2D pre-extracted feature matrices.

        Args:
            **kwargs: Must include "real" and "generated" arrays.

        Returns:
            Dict with "real" and "generated" feature arrays.

        Raises:
            RuntimeError: If raw 4D images are passed when no feature extractor
                was attached at construction (pass ``load_backbone=True`` or
                ``feature_extractor=...`` to ``FIDMetric(...)``).
        """
        real = jnp.asarray(kwargs["real"])
        generated = jnp.asarray(kwargs["generated"])
        if real.ndim > _FEATURE_MATRIX_NDIM or generated.ndim > _FEATURE_MATRIX_NDIM:
            extractor = _require_feature_extractor("FIDMetric", self._feature_extractor)
            if real.ndim > _FEATURE_MATRIX_NDIM:
                real = _extract_inception_features(
                    extractor, real, resize=self._resize, normalize=self._normalize
                )
            if generated.ndim > _FEATURE_MATRIX_NDIM:
                generated = _extract_inception_features(
                    extractor, generated, resize=self._resize, normalize=self._normalize
                )
        return {"real": real, "generated": generated}

    def _accumulate(self, features: dict[str, jax.Array]) -> None:
        """Accumulate feature batches.

        Args:
            features: Dict with "real" and "generated" feature arrays.
        """
        self._real_features.append(features["real"])
        self._gen_features.append(features["generated"])

    def _compute_from_accumulated(self) -> dict[str, float]:  # noqa: DOC502  # raised by frechet_feature_distance
        """Compute FID from accumulated features.

        Returns:
            {"fid": <value>} or {"fid": inf} if no features accumulated.

        Raises:
            ValueError: If either side accumulated fewer than two samples.
        """
        if not self._real_features or not self._gen_features:
            return {"fid": float("inf")}

        real_all = jnp.concatenate(self._real_features, axis=0)
        gen_all = jnp.concatenate(self._gen_features, axis=0)
        return {"fid": float(frechet_feature_distance(real_all, gen_all))}


class InceptionScoreMetric(FrozenBackboneMetric[jax.Array]):
    """Inception Score using InceptionV3 class probabilities.

    IS = exp(E[KL(p(y|x) || p(y))])

    Measures quality (low entropy per-image) and diversity
    (high entropy marginal). Higher is better. Accepts either pre-computed
    class probabilities via ``update(probabilities=...)`` or raw channels-last
    RGB images via ``update(images=...)``.

    Examples:
        >>> is_metric = InceptionScoreMetric()
        >>> is_metric.update(probabilities=class_probs)
        >>> result = is_metric.compute()  # {"inception_score": 8.5}
    """

    def __init__(  # noqa: DOC502  # raised by _resolve_feature_extractor
        self,
        *,
        feature_extractor: InceptionV3Features | Callable[[jax.Array], jax.Array] | None = None,
        load_backbone: bool = False,
        resize: bool = True,
        normalize: bool = True,
        weights_path: str | Path | None = None,
    ) -> None:
        """Initialize Inception Score metric.

        Args:
            feature_extractor: Optional InceptionV3 classifier or callable
                returning class probabilities from raw 4D RGB images.
            load_backbone: If ``True`` and ``feature_extractor`` is ``None``,
                load a pretrained :class:`InceptionV3Features` backbone at
                construction for raw 4D image evaluation. Default ``False``
                keeps pre-computed class-probability evaluation lightweight.
            resize: Resize raw images to ``(299, 299)`` using bilinear interpolation
                with ``antialias=False`` (matching ``pytorch-fid``
                ``F.interpolate(..., mode="bilinear", align_corners=False)``;
                results differ from ``clean-fid`` antialiased resizing,
                Parmar et al., CVPR 2022).
            normalize: Map raw images from ``[0, 1]`` to ``[-1, 1]`` before InceptionV3.
            weights_path: Optional local InceptionV3 checkpoint path for offline use
                when ``load_backbone=True``.

        Raises:
            ValueError: If ``load_backbone=True`` is combined with ``feature_extractor``,
                or ``weights_path`` is supplied without ``load_backbone=True``.
        """
        super().__init__(name="inception_score")
        self._feature_extractor: InceptionV3Features | Callable[[jax.Array], jax.Array] | None = (
            _resolve_feature_extractor(
                "InceptionScoreMetric",
                feature_extractor=feature_extractor,
                load_backbone=load_backbone,
                weights_path=weights_path,
                load_fn=lambda: InceptionV3Features(pretrained=True, weights_path=weights_path),
            )
        )
        self._resize = resize
        self._normalize = normalize
        self._all_probs: list[jax.Array] = []

    def reset(self) -> None:
        """Reset accumulated probabilities."""
        self._all_probs = []

    def _extract_features(self, **kwargs: ArrayLike) -> jax.Array:  # noqa: DOC502, DOC503  # RuntimeError raised by _require_feature_extractor
        """Extract or pass through class probabilities.

        Args:
            **kwargs: Either ``probabilities`` of shape ``(batch_size, num_classes)``
                or ``images`` of shape ``(batch_size, H, W, 3)``.

        Returns:
            Probability array of shape ``(batch_size, num_classes)``.

        Raises:
            ValueError: If neither ``probabilities`` nor ``images`` is provided,
                or if both are provided simultaneously.
            RuntimeError: If ``images`` is passed when no feature extractor was
                attached at construction (pass ``load_backbone=True`` or
                ``feature_extractor=...`` to ``InceptionScoreMetric(...)``).
        """
        has_probs = "probabilities" in kwargs
        has_images = "images" in kwargs
        if has_probs == has_images:
            raise ValueError("Specify exactly one of 'probabilities' or 'images'.")
        if has_probs:
            return jnp.asarray(kwargs["probabilities"])
        extractor = _require_feature_extractor("InceptionScoreMetric", self._feature_extractor)
        images = jnp.asarray(kwargs["images"])
        return _extract_inception_probabilities(
            extractor, images, resize=self._resize, normalize=self._normalize
        )

    def _accumulate(self, features: jax.Array) -> None:
        """Accumulate probability batches.

        Args:
            features: Probability array of shape (batch_size, num_classes).
        """
        self._all_probs.append(features)

    def _compute_from_accumulated(self) -> dict[str, float]:
        """Compute Inception Score from accumulated probabilities.

        Returns:
            {"inception_score": <value>} or {"inception_score": 0.0} if empty.
        """
        if not self._all_probs:
            return {"inception_score": 0.0}

        all_probs = jnp.concatenate(self._all_probs, axis=0)
        return {"inception_score": float(inception_score(all_probs, splits=1))}


class LPIPSMetric(LearnedMetric):
    """Learned Perceptual Image Patch Similarity (Zhang et al., CVPR 2018, Eq. 1).

    Computes per-layer unit L2 channel-normalized squared feature differences,
    weights each channel through a bias-free non-negative linear projection,
    averages spatially over ``(H, W)``, and sums across feature layers.

    Bundled v0.1 linear calibration weights for the ``alex``, ``vgg``, and
    ``squeeze`` torchvision backbones (converted from ``lpips`` 0.1.4,
    BSD-2-Clause) are loaded automatically when ``pretrained=True``. These
    weights are calibrated for channels-last features extracted after
    :func:`scale_lpips_images` at the exact ``lpips`` 0.1.4 torchvision taps
    (``lpips/pretrained_networks.py:56-132``):

    - ``"alex"``: ``relu1`` through ``relu5``, channels ``(64, 192, 384, 256, 256)``.
    - ``"vgg"``: ``relu1_2``, ``relu2_2``, ``relu3_3``, ``relu4_3``, ``relu5_3``,
      channels ``(64, 128, 256, 512, 512)``.
    - ``"squeeze"``: seven slices (``slice1`` through ``slice7``), channels
      ``(64, 128, 256, 384, 384, 512, 512)``.

    Examples:
        >>> lpips = LPIPSMetric(backbone="vgg")
        >>> scores = lpips.compute_per_sample(features_a, features_b)
    """

    def __init__(
        self,
        *,
        backbone: LPIPSBackbone | None = "vgg",
        feature_channels: tuple[int, ...] | None = None,
        pretrained: bool = True,
        rngs: nnx.Rngs | None = None,
        eps: float = 1e-10,
        feature_extractor: nnx.Module | None = None,
        load_backbone: bool = False,
        weights_path: str | Path | None = None,
    ) -> None:
        """Initialize LPIPS metric.

        Args:
            backbone: Named pretrained backbone whose v0.1 calibration weights
                and channel layout apply (``"alex"``, ``"vgg"``, or ``"squeeze"``),
                or ``None`` when providing custom ``feature_channels`` with
                ``pretrained=False``.
            feature_channels: Explicit per-layer channel counts. Optional when
                ``backbone`` is named.
            pretrained: If ``True``, load bundled v0.1 calibration weights for
                ``backbone`` and mark the metric calibrated for evaluation.
            rngs: RNG streams for initializing uncalibrated layers when
                ``pretrained=False``. Optional when ``pretrained=True``.
            eps: Normalization denominator offset matching ``lpips`` 0.1.4
                (``1e-10``).
            feature_extractor: Optional Flax NNX feature extractor module for
                end-to-end raw image evaluation via :meth:`compute_from_images`.
            load_backbone: If ``True`` and ``feature_extractor`` is ``None``,
                load the pretrained torchvision backbone for ``backbone`` at
                construction so raw-image calls (``compute_from_images`` or
                ``update(images_a=..., images_b=...)``) work eagerly and under
                ``jax.jit`` and ``nnx.jit`` with a fixed NNX module structure.
            weights_path: Optional local backbone checkpoint path for offline use
                when ``load_backbone=True``.

        Raises:
            ValueError: If backbone/channel arguments are invalid, ``eps <= 0``,
                ``load_backbone=True`` without a named ``backbone``,
                ``load_backbone=True`` together with ``feature_extractor``,
                ``weights_path`` without ``load_backbone=True``, or
                ``pretrained=False`` is requested without ``rngs``.
        """
        super().__init__(name="lpips")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")
        channels = _resolve_lpips_channels(backbone, feature_channels, pretrained=pretrained)
        self._backbone: LPIPSBackbone | None = backbone
        self._feature_channels: tuple[int, ...] = channels
        self._eps: float = float(eps)
        self.deterministic: bool = True
        self._calibrated: bool = False

        def _load_lpips() -> nnx.Module:
            if backbone is None:
                raise ValueError("load_backbone=True requires a named backbone.")
            return load_lpips_backbone(backbone, pretrained=True, weights_path=weights_path)

        self._feature_extractor: nnx.Module | None = nnx.data(
            _resolve_feature_extractor(
                "LPIPSMetric",
                feature_extractor=feature_extractor,
                load_backbone=load_backbone,
                weights_path=weights_path,
                load_fn=_load_lpips,
            )
        )
        if pretrained and backbone is not None:
            self._layer_weights = nnx.List(
                [nnx.Param(jnp.zeros((ch, 1), dtype=jnp.float32)) for ch in channels]
            )
            self.load_weights(_load_pretrained_lpips_weights(backbone))
        else:
            if rngs is None:
                raise ValueError("rngs is required when pretrained=False.")
            init_fn = nnx.initializers.lecun_normal()
            self._layer_weights = nnx.List(
                [nnx.Param(init_fn(rngs.params(), (ch, 1), jnp.float32)) for ch in channels]
            )
        self._average = nnx.metrics.Average()

    @property
    def backbone(self) -> LPIPSBackbone | None:
        """Named backbone whose v0.1 calibration layout this metric uses, or ``None``."""
        return self._backbone

    @property
    def feature_channels(self) -> tuple[int, ...]:
        """Per-layer channel counts expected on the trailing axis of each feature map."""
        return self._feature_channels

    @property
    def is_calibrated(self) -> bool:
        """Whether calibrated non-negative channel weights have been loaded."""
        return self._calibrated

    def load_weights(self, weights: Sequence[ArrayLike]) -> None:
        """Load non-negative per-channel calibration weights for all layers.

        Args:
            weights: Sequence of 1D arrays of shape ``(C_l,)`` or 2D arrays of
                shape ``(C_l, 1)``, one per layer, with finite non-negative entries.

        Raises:
            ValueError: If layer counts, channel shapes, finiteness, or
                non-negativity constraints are violated.
        """
        if len(weights) != len(self._layer_weights):
            raise ValueError(
                f"Expected {len(self._layer_weights)} weight arrays, got {len(weights)}."
            )
        kernels: list[jax.Array] = []
        for idx, (weight, expected_ch) in enumerate(
            zip(weights, self._feature_channels, strict=True)
        ):
            arr = jnp.asarray(weight, dtype=jnp.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.shape != (expected_ch, 1):
                raise ValueError(
                    f"Layer {idx} weight shape must be ({expected_ch},) or ({expected_ch}, 1), "
                    f"got {arr.shape}."
                )
            if not bool(jnp.all(jnp.isfinite(arr))):
                raise ValueError(f"Layer {idx} calibration weights must be finite.")
            if bool(jnp.any(arr < 0.0)):
                raise ValueError(f"Layer {idx} calibration weights must be non-negative.")
            kernels.append(arr)
        for param, kernel in zip(self._layer_weights, kernels, strict=True):
            param[...] = kernel
        self._calibrated = True

    def clamp_weights(self) -> None:
        """Clamp all channel calibration weights to be non-negative in place.

        Matches post-step non-negativity projection in ``lpips`` 0.1.4
        (``lpips/trainer.py:104-107``).
        """
        for param in self._layer_weights:
            param[...] = jnp.maximum(param[...], jnp.asarray(0.0, dtype=param[...].dtype))

    def reset(self) -> None:
        """Reset accumulated per-sample score totals and counts."""
        self._average.reset()

    def compute_per_sample(
        self,
        features_a: Sequence[ArrayLike],
        features_b: Sequence[ArrayLike],
    ) -> jax.Array:
        """Compute pure-JAX per-sample LPIPS distances with zero host syncs.

        Implements Zhang et al. (2018, Eq. 1) using channel-wise L2
        normalization ``x / (safe_norm(x) + eps)``, elementwise squared
        differences, bias-free per-channel linear weighting, spatial mean over
        ``(H, W)``, and summation over layers.

        Args:
            features_a: Per-layer channels-last feature maps of the first input,
                each of shape ``(B, H, W, C_l)`` or unbatched ``(H, W, C_l)``.
            features_b: Per-layer channels-last feature maps of the second input,
                matching ``features_a`` in length and shapes.

        Returns:
            Pure-JAX distance array of shape ``(B,)`` for 4D inputs or scalar
            ``()`` for 3D inputs.

        Raises:
            RuntimeError: If calibration weights are uninitialized outside
                fitting mode (``train()``).
            ValueError: If layer counts, feature ranks, shapes, or channel
                counts do not match.
        """
        if not self._calibrated and self.deterministic:
            raise RuntimeError(
                "LPIPSMetric calibration weights are uninitialized; load pretrained "
                "backbone weights (pretrained=True), call load_weights(...), or "
                "switch to fitting mode via train()."
            )
        if len(features_a) != len(self._layer_weights) or len(features_b) != len(
            self._layer_weights
        ):
            raise ValueError(
                f"Expected {len(self._layer_weights)} feature layers, got "
                f"{len(features_a)} and {len(features_b)}."
            )

        total: jax.Array | None = None
        out_dtype: jnp.dtype | None = None
        for idx, (layer_a, layer_b, param, expected_ch) in enumerate(
            zip(features_a, features_b, self._layer_weights, self._feature_channels, strict=True)
        ):
            fa = jnp.asarray(layer_a)
            fb = jnp.asarray(layer_b)
            _validate_lpips_feature_pair(fa, fb, expected_channels=expected_ch, layer_idx=idx)
            if out_dtype is None:
                out_dtype = fa.dtype
            # Compute channel norms, eps guard, and channel sum in at least float32 so
            # eps=1e-10 does not underflow to 0.0 in float16 (avoiding 0/0 NaN on zero maps).
            work_dtype = working_float_dtype(fa.dtype)
            fa_w = fa.astype(work_dtype)
            fb_w = fb.astype(work_dtype)
            eps = jnp.asarray(self._eps, dtype=work_dtype)
            da = pow2_divisor(jnp.max(jnp.abs(fa_w), axis=-1, keepdims=True))
            db = pow2_divisor(jnp.max(jnp.abs(fb_w), axis=-1, keepdims=True))
            fa_s = fa_w / da
            fb_s = fb_w / db
            ya = fa_s / (safe_norm(fa_s, axis=-1, keepdims=True) + eps / da)
            yb = fb_s / (safe_norm(fb_s, axis=-1, keepdims=True) + eps / db)
            diff_sq = jnp.square(ya - yb)
            kernel = param[...].astype(work_dtype)
            weighted = jnp.matmul(diff_sq, kernel, precision=jax.lax.Precision.HIGHEST)[..., 0]
            layer_dist = jnp.mean(weighted, axis=(-2, -1))
            total = layer_dist if total is None else total + layer_dist

        if total is None or out_dtype is None:
            raise ValueError("LPIPSMetric requires at least one feature layer.")
        return total.astype(out_dtype)

    def compute_from_images(  # noqa: DOC502  # raised by _require_feature_extractor
        self,
        images_a: ArrayLike,
        images_b: ArrayLike,
        *,
        normalize: bool = False,
    ) -> jax.Array:
        """Compute end-to-end per-sample LPIPS distances directly from RGB images.

        Applies :func:`scale_lpips_images`, extracts backbone feature maps using
        the extractor configured at construction, and evaluates
        :meth:`compute_per_sample`.

        Args:
            images_a: Channels-last RGB images of shape ``(B, H, W, 3)`` or
                ``(H, W, 3)`` in ``[-1, 1]`` (or ``[0, 1]`` when ``normalize=True``).
            images_b: Second channels-last RGB image batch matching ``images_a``.
            normalize: Map inputs from ``[0, 1]`` to ``[-1, 1]`` before scaling.

        Returns:
            Per-sample LPIPS distances of shape ``(B,)`` or scalar ``()``.

        Raises:
            RuntimeError: If no feature extractor was attached at construction
                (pass ``load_backbone=True`` or ``feature_extractor=...`` to
                ``LPIPSMetric(...)``).
        """
        extractor = _require_feature_extractor("LPIPSMetric", self._feature_extractor)
        scaled_a = scale_lpips_images(images_a, normalize=normalize)
        scaled_b = scale_lpips_images(images_b, normalize=normalize)
        features_a = extractor(scaled_a)
        features_b = extractor(scaled_b)
        return self.compute_per_sample(features_a, features_b)

    def update(
        self,
        *,
        features_a: Sequence[ArrayLike] | None = None,
        features_b: Sequence[ArrayLike] | None = None,
        images_a: ArrayLike | None = None,
        images_b: ArrayLike | None = None,
        normalize: bool = False,
    ) -> None:
        """Accumulate per-sample LPIPS scores from features or raw RGB images.

        Args:
            features_a: Per-layer channels-last feature maps of the first images.
            features_b: Per-layer channels-last feature maps of the second images.
            images_a: Channels-last RGB images of the first batch.
            images_b: Channels-last RGB images of the second batch.
            normalize: Map raw images from ``[0, 1]`` to ``[-1, 1]`` before scaling.

        Raises:
            ValueError: If neither a feature pair nor an image pair is provided,
                or if both pairs are supplied simultaneously.
        """
        has_any_features = features_a is not None or features_b is not None
        has_any_images = images_a is not None or images_b is not None
        if has_any_features and has_any_images:
            raise ValueError(
                "Specify either (features_a, features_b) or (images_a, images_b), not both."
            )
        if features_a is not None and features_b is not None:
            per_sample = jnp.atleast_1d(self.compute_per_sample(features_a, features_b))
        elif images_a is not None and images_b is not None:
            per_sample = jnp.atleast_1d(
                self.compute_from_images(images_a, images_b, normalize=normalize)
            )
        else:
            raise ValueError(
                "Specify both features_a and features_b, or both images_a and images_b."
            )
        self._average.update(values=per_sample.astype(jnp.float32))

    def compute(self) -> dict[str, float]:
        """Compute mean LPIPS over all accumulated samples.

        Returns:
            ``{"lpips": <value>}`` or ``{"lpips": nan}`` if no updates occurred.
        """
        count = int(self._average.count[...])
        if count == 0:
            return {"lpips": float("nan")}
        return {"lpips": float(self._average.total[...] / jnp.asarray(count, dtype=jnp.float32))}


__all__ = [
    "LPIPS_BACKBONE_CHANNELS",
    "AlexNetFeatures",
    "FIDMetric",
    "InceptionScoreMetric",
    "InceptionV3Features",
    "LPIPSBackbone",
    "LPIPSMetric",
    "SqueezeNetFeatures",
    "VGG16Features",
    "load_lpips_backbone",
    "scale_lpips_images",
]
