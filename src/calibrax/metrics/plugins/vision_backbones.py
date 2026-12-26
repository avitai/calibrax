"""Pretrained Flax NNX vision feature extractors for LPIPS, FID, and Inception Score.

Architectures and layer taps match ``lpips`` 0.1.4
(``lpips/pretrained_networks.py:56-132``), ``torchvision`` ``IMAGENET1K_V1``
(LPIPS backbones), and the TensorFlow 2015-12-05 ``fid_inception_v3`` graph
(Heusel et al. 2017; Salimans et al. 2016; ``mseitzer/pytorch-fid``
``src/pytorch_fid/inception.py:195-341``; ``matthias-wright/jax-fid``):

- :class:`AlexNetFeatures`: ``relu1``..``relu5``, channels ``(64, 192, 384, 256, 256)``.
- :class:`VGG16Features`: ``relu1_2``..``relu5_3``, channels ``(64, 128, 256, 512, 512)``.
- :class:`SqueezeNetFeatures`: ``slice1``..``slice7``, channels
  ``(64, 128, 256, 384, 384, 512, 512)``, with exact ``ceil_mode=True`` max pooling.
- :class:`InceptionV3Features`: 2048-D ``pool3`` features for FID and 1008-class
  logits/probabilities for Inception Score (TF 2015-12-05 ``fid_inception_v3``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from flax.typing import PrecisionLike
from jax.typing import ArrayLike, DTypeLike

from calibrax.metrics.plugins._vision_weights import (
    ALEXNET_WEIGHTS,
    INCEPTION_V3_WEIGHTS,
    load_vision_weight_tensors,
    SQUEEZENET1_1_WEIGHTS,
    VGG16_WEIGHTS,
)


_INCEPTION_DEFAULT_SIZE = (299, 299)
_RGB_CHANNELS = 3
_MIN_IMAGE_NDIM = 3
_MAX_IMAGE_NDIM = 4


@dataclass(frozen=True)
class _LayerSpec:
    """Shared compute dtype, parameter dtype, and dot precision for backbone blocks."""

    dtype: jnp.dtype
    param_dtype: jnp.dtype
    precision: PrecisionLike


def _make_layer_spec(
    dtype: DTypeLike | None,
    param_dtype: DTypeLike | None,
    precision: PrecisionLike,
) -> _LayerSpec:
    """Build a resolved ``_LayerSpec`` with explicit compute and parameter dtypes."""
    resolved_dtype = jnp.dtype(jnp.float32 if dtype is None else dtype)
    resolved_param_dtype = resolved_dtype if param_dtype is None else jnp.dtype(param_dtype)
    return _LayerSpec(
        dtype=resolved_dtype,
        param_dtype=resolved_param_dtype,
        precision=precision,
    )


def _resolve_rngs(rngs: nnx.Rngs | None, *, pretrained: bool) -> nnx.Rngs:
    """Resolve initialization RNGs, requiring explicit ``rngs`` when ``pretrained=False``."""
    if rngs is not None:
        return rngs
    if not pretrained:
        raise ValueError("rngs is required when pretrained=False.")
    return nnx.Rngs(
        0
    )  # substrax-allow: seed-literal: placeholder overwritten by pretrained weights


def _as_batched_rgb(images: ArrayLike, dtype: jnp.dtype) -> tuple[jax.Array, bool]:
    """Validate 3D/4D channels-last RGB input and add a leading batch axis if 3D."""
    arr = jnp.asarray(images)
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        arr = arr.astype(dtype)
    if not (_MIN_IMAGE_NDIM <= arr.ndim <= _MAX_IMAGE_NDIM) or arr.shape[-1] != _RGB_CHANNELS:
        raise ValueError(
            f"Expected channels-last RGB images with shape (H, W, 3) or (B, H, W, 3), "
            f"got {arr.shape}."
        )
    if arr.ndim == _MIN_IMAGE_NDIM:
        return arr[None, ...], True
    return arr, False


def _max_pool_ceil_2d(
    x: jax.Array,
    *,
    window_shape: tuple[int, int] = (3, 3),
    strides: tuple[int, int] = (2, 2),
) -> jax.Array:
    """2D max-pooling matching PyTorch ``MaxPool2d(..., ceil_mode=True)``."""
    kh, kw = window_shape
    sh, sw = strides
    h, w = x.shape[1], x.shape[2]
    pad_h = (sh - ((h - kh) % sh)) % sh if h >= kh else kh - h
    pad_w = (sw - ((w - kw) % sw)) % sw if w >= kw else kw - w
    # Match PyTorch ceil_mode: never add an extra window starting strictly outside [0, h).
    if pad_h > 0 and ((h - kh + pad_h) // sh) * sh >= h:
        pad_h = 0
    if pad_w > 0 and ((w - kw + pad_w) // sw) * sw >= w:
        pad_w = 0
    # Python float -jnp.inf triggers JAX's reduce_window_max_p (VJP & debug_infs safe).
    return jax.lax.reduce_window(
        x,
        -jnp.inf,
        jax.lax.max,
        window_dimensions=(1, kh, kw, 1),
        window_strides=(1, sh, sw, 1),
        padding=((0, 0), (0, pad_h), (0, pad_w), (0, 0)),
    )


def _avg_pool_2d_count_exclude_pad(
    x: jax.Array,
    *,
    window_shape: tuple[int, int] = (3, 3),
    strides: tuple[int, int] = (1, 1),
    padding: tuple[tuple[int, int], tuple[int, int]] = ((1, 1), (1, 1)),
) -> jax.Array:
    """Strict-promotion-safe 2D average pooling with ``count_include_pad=False``.

    Matches TensorFlow ``AVG`` pooling and ``pytorch-fid``
    ``F.avg_pool2d(..., count_include_pad=False)`` in ``FIDInceptionA``,
    ``FIDInceptionC``, and ``FIDInceptionE_1``. Flax 0.12.12 ``nnx.avg_pool``
    promotes against ``float64`` constants under ``jax.enable_x64(True)`` +
    ``jax.numpy_dtype_promotion("strict")``.
    """
    kh, kw = window_shape
    sh, sw = strides
    pad_spec = ((0, 0), padding[0], padding[1], (0, 0))
    # Python float 0.0 triggers JAX's reduce_window_sum_p (VJP-differentiable and strict-dtype safe).
    summed = jax.lax.reduce_window(
        x,
        0.0,
        jax.lax.add,
        window_dimensions=(1, kh, kw, 1),
        window_strides=(1, sh, sw, 1),
        padding=pad_spec,
    )
    ones = jnp.ones((1, x.shape[1], x.shape[2], 1), dtype=x.dtype)
    counts = jax.lax.reduce_window(
        ones,
        0.0,
        jax.lax.add,
        window_dimensions=(1, kh, kw, 1),
        window_strides=(1, sh, sw, 1),
        padding=pad_spec,
    )
    return summed / counts


def _set_conv_weights(
    conv: nnx.Conv,
    kernel: np.ndarray,
    bias: np.ndarray | None,
    *,
    from_oihw: bool,
    param_dtype: jnp.dtype,
) -> None:
    """Assign verified NumPy kernel (and optional bias) onto an ``nnx.Conv`` layer."""
    hwio = np.transpose(kernel, (2, 3, 1, 0)) if from_oihw else kernel
    conv.kernel.set_value(jnp.asarray(hwio, dtype=param_dtype))
    if bias is not None and conv.bias is not None:
        conv.bias.set_value(jnp.asarray(bias, dtype=param_dtype))


class AlexNetFeatures(nnx.Module):
    """Pretrained AlexNet feature extractor with ``lpips`` 0.1.4 ``relu1``..``relu5`` taps.

    Expects channels-last RGB inputs scaled by :func:`scale_lpips_images`.
    """

    def __init__(
        self,
        *,
        pretrained: bool = True,
        weights_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        rngs: nnx.Rngs | None = None,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike | None = None,
        precision: PrecisionLike = jax.lax.Precision.HIGHEST,
    ) -> None:
        """Initialize AlexNet feature extractor."""
        spec = _make_layer_spec(dtype, param_dtype, precision)
        init_rngs = _resolve_rngs(rngs, pretrained=pretrained)
        self._dtype = spec.dtype
        self.conv1 = nnx.Conv(
            3,
            64,
            kernel_size=(11, 11),
            strides=(4, 4),
            padding=2,
            dtype=spec.dtype,
            param_dtype=spec.param_dtype,
            precision=spec.precision,
            rngs=init_rngs,
        )
        self.conv2 = nnx.Conv(
            64,
            192,
            kernel_size=(5, 5),
            padding=2,
            dtype=spec.dtype,
            param_dtype=spec.param_dtype,
            precision=spec.precision,
            rngs=init_rngs,
        )
        self.conv3 = nnx.Conv(
            192,
            384,
            kernel_size=(3, 3),
            padding=1,
            dtype=spec.dtype,
            param_dtype=spec.param_dtype,
            precision=spec.precision,
            rngs=init_rngs,
        )
        self.conv4 = nnx.Conv(
            384,
            256,
            kernel_size=(3, 3),
            padding=1,
            dtype=spec.dtype,
            param_dtype=spec.param_dtype,
            precision=spec.precision,
            rngs=init_rngs,
        )
        self.conv5 = nnx.Conv(
            256,
            256,
            kernel_size=(3, 3),
            padding=1,
            dtype=spec.dtype,
            param_dtype=spec.param_dtype,
            precision=spec.precision,
            rngs=init_rngs,
        )

        if pretrained:
            tensors = load_vision_weight_tensors(
                ALEXNET_WEIGHTS, weights_path=weights_path, cache_dir=cache_dir
            )
            for idx, conv in enumerate(
                (self.conv1, self.conv2, self.conv3, self.conv4, self.conv5), start=1
            ):
                _set_conv_weights(
                    conv,
                    tensors[f"conv{idx}.kernel"],
                    tensors[f"conv{idx}.bias"],
                    from_oihw=False,
                    param_dtype=spec.param_dtype,
                )

    def __call__(self, images: ArrayLike) -> tuple[jax.Array, ...]:
        """Extract ``(relu1, relu2, relu3, relu4, relu5)`` feature maps."""
        x, was_unbatched = _as_batched_rgb(images, self._dtype)
        act1 = nnx.relu(self.conv1(x))
        act2 = nnx.relu(self.conv2(nnx.max_pool(act1, window_shape=(3, 3), strides=(2, 2))))
        act3 = nnx.relu(self.conv3(nnx.max_pool(act2, window_shape=(3, 3), strides=(2, 2))))
        act4 = nnx.relu(self.conv4(act3))
        act5 = nnx.relu(self.conv5(act4))
        taps = (act1, act2, act3, act4, act5)
        if was_unbatched:
            return tuple(t[0] for t in taps)
        return taps


class VGG16Features(nnx.Module):
    """Pretrained VGG16 feature extractor with ``lpips`` 0.1.4 ``relu1_2``..``relu5_3`` taps.

    Expects channels-last RGB inputs scaled by :func:`scale_lpips_images`.
    """

    def __init__(
        self,
        *,
        pretrained: bool = True,
        weights_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        rngs: nnx.Rngs | None = None,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike | None = None,
        precision: PrecisionLike = jax.lax.Precision.HIGHEST,
    ) -> None:
        """Initialize VGG16 feature extractor."""
        spec = _make_layer_spec(dtype, param_dtype, precision)
        init_rngs = _resolve_rngs(rngs, pretrained=pretrained)
        self._dtype = spec.dtype
        block_specs: tuple[tuple[int, int, int], ...] = (
            (3, 64, 2),
            (64, 128, 2),
            (128, 256, 3),
            (256, 512, 3),
            (512, 512, 3),
        )
        blocks: list[nnx.List[nnx.Conv]] = []
        for in_ch, out_ch, count in block_specs:
            convs: list[nnx.Conv] = []
            cur_in = in_ch
            for _ in range(count):
                convs.append(
                    nnx.Conv(
                        cur_in,
                        out_ch,
                        kernel_size=(3, 3),
                        padding=1,
                        dtype=spec.dtype,
                        param_dtype=spec.param_dtype,
                        precision=spec.precision,
                        rngs=init_rngs,
                    )
                )
                cur_in = out_ch
            blocks.append(nnx.List(convs))
        self.blocks = nnx.List(blocks)

        if pretrained:
            tensors = load_vision_weight_tensors(
                VGG16_WEIGHTS, weights_path=weights_path, cache_dir=cache_dir
            )
            for block_idx, block in enumerate(self.blocks, start=1):
                for conv_idx, conv in enumerate(block):
                    prefix = f"conv{block_idx}.conv.layers.{conv_idx * 2}"
                    _set_conv_weights(
                        conv,
                        tensors[f"{prefix}.kernel"],
                        tensors[f"{prefix}.bias"],
                        from_oihw=False,
                        param_dtype=spec.param_dtype,
                    )

    def __call__(self, images: ArrayLike) -> tuple[jax.Array, ...]:
        """Extract ``(relu1_2, relu2_2, relu3_3, relu4_3, relu5_3)`` feature maps."""
        x, was_unbatched = _as_batched_rgb(images, self._dtype)
        taps: list[jax.Array] = []
        for idx, block in enumerate(self.blocks):
            if idx > 0:
                x = nnx.max_pool(x, window_shape=(2, 2), strides=(2, 2))
            for conv in block:
                x = nnx.relu(conv(x))
            taps.append(x[0] if was_unbatched else x)
        return tuple(taps)


class _FireBlock(nnx.Module):
    """SqueezeNet Fire module (1x1 squeeze followed by parallel 1x1 and 3x3 expand)."""

    def __init__(
        self,
        in_channels: int,
        squeeze_channels: int,
        expand_channels: int,
        *,
        spec: _LayerSpec,
        rngs: nnx.Rngs,
    ) -> None:
        self.squeeze = nnx.Conv(
            in_channels,
            squeeze_channels,
            kernel_size=(1, 1),
            dtype=spec.dtype,
            param_dtype=spec.param_dtype,
            precision=spec.precision,
            rngs=rngs,
        )
        self.expand1x1 = nnx.Conv(
            squeeze_channels,
            expand_channels,
            kernel_size=(1, 1),
            dtype=spec.dtype,
            param_dtype=spec.param_dtype,
            precision=spec.precision,
            rngs=rngs,
        )
        self.expand3x3 = nnx.Conv(
            squeeze_channels,
            expand_channels,
            kernel_size=(3, 3),
            padding=1,
            dtype=spec.dtype,
            param_dtype=spec.param_dtype,
            precision=spec.precision,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        squeezed = nnx.relu(self.squeeze(x))
        return jnp.concatenate(
            (nnx.relu(self.expand1x1(squeezed)), nnx.relu(self.expand3x3(squeezed))),
            axis=-1,
        )


class SqueezeNetFeatures(nnx.Module):
    """Pretrained SqueezeNet 1.1 feature extractor with ``lpips`` 0.1.4 ``slice1``..``slice7`` taps.

    Matches torchvision ``squeezenet1_1.features`` including ``ceil_mode=True``
    max-pooling on both odd and even spatial dimensions.
    """

    def __init__(
        self,
        *,
        pretrained: bool = True,
        weights_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        rngs: nnx.Rngs | None = None,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike | None = None,
        precision: PrecisionLike = jax.lax.Precision.HIGHEST,
    ) -> None:
        """Initialize SqueezeNet 1.1 feature extractor."""
        spec = _make_layer_spec(dtype, param_dtype, precision)
        init_rngs = _resolve_rngs(rngs, pretrained=pretrained)
        self._dtype = spec.dtype
        self.conv0 = nnx.Conv(
            3,
            64,
            kernel_size=(3, 3),
            strides=(2, 2),
            padding="VALID",
            dtype=spec.dtype,
            param_dtype=spec.param_dtype,
            precision=spec.precision,
            rngs=init_rngs,
        )
        # Fire block specs paired with torchvision features indices: (tv_idx, in_c, sq_c, exp_c).
        fire_specs: tuple[tuple[int, int, int, int], ...] = (
            (3, 64, 16, 64),
            (4, 128, 16, 64),
            (6, 128, 32, 128),
            (7, 256, 32, 128),
            (9, 256, 48, 192),
            (10, 384, 48, 192),
            (11, 384, 64, 256),
            (12, 512, 64, 256),
        )
        self.fires = nnx.List(
            [
                _FireBlock(in_c, sq_c, exp_c, spec=spec, rngs=init_rngs)
                for _, in_c, sq_c, exp_c in fire_specs
            ]
        )

        if pretrained:
            tensors = load_vision_weight_tensors(
                SQUEEZENET1_1_WEIGHTS, weights_path=weights_path, cache_dir=cache_dir
            )
            _set_conv_weights(
                self.conv0,
                tensors["features.0.weight"],
                tensors["features.0.bias"],
                from_oihw=True,
                param_dtype=spec.param_dtype,
            )
            for fire, (tv_idx, _, _, _) in zip(self.fires, fire_specs, strict=True):
                for part in ("squeeze", "expand1x1", "expand3x3"):
                    _set_conv_weights(
                        getattr(fire, part),
                        tensors[f"features.{tv_idx}.{part}.weight"],
                        tensors[f"features.{tv_idx}.{part}.bias"],
                        from_oihw=True,
                        param_dtype=spec.param_dtype,
                    )

    def __call__(self, images: ArrayLike) -> tuple[jax.Array, ...]:
        """Extract seven SqueezeNet 1.1 feature maps matching ``lpips`` 0.1.4."""
        x, was_unbatched = _as_batched_rgb(images, self._dtype)
        s1 = nnx.relu(self.conv0(x))
        h = _max_pool_ceil_2d(s1)
        h = self.fires[0](h)
        s2 = self.fires[1](h)
        h = _max_pool_ceil_2d(s2)
        h = self.fires[2](h)
        s3 = self.fires[3](h)
        h = _max_pool_ceil_2d(s3)
        s4 = self.fires[4](h)
        s5 = self.fires[5](s4)
        s6 = self.fires[6](s5)
        s7 = self.fires[7](s6)
        taps = (s1, s2, s3, s4, s5, s6, s7)
        if was_unbatched:
            return tuple(t[0] for t in taps)
        return taps


class _BasicConv2d(nnx.Module):
    """InceptionV3 Conv2d(bias=False) + BatchNorm2d(eps=1e-3, eval) + ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: tuple[int, int],
        strides: tuple[int, int] = (1, 1),
        padding: tuple[tuple[int, int], tuple[int, int]] | str = "VALID",
        spec: _LayerSpec,
        rngs: nnx.Rngs,
    ) -> None:
        self.conv = nnx.Conv(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            strides=strides,
            padding=padding,
            use_bias=False,
            dtype=spec.dtype,
            param_dtype=spec.param_dtype,
            precision=spec.precision,
            rngs=rngs,
        )
        self.bn = nnx.BatchNorm(
            out_channels,
            epsilon=1e-3,
            use_running_average=True,
            dtype=spec.dtype,
            param_dtype=spec.param_dtype,
            rngs=rngs,
        )

    def load_from_state(
        self, tensors: dict[str, np.ndarray], prefix: str, *, param_dtype: jnp.dtype
    ) -> None:
        """Load torchvision ``BasicConv2d`` conv + BatchNorm parameters."""
        _set_conv_weights(
            self.conv,
            tensors[f"{prefix}.conv.weight"],
            None,
            from_oihw=True,
            param_dtype=param_dtype,
        )
        if self.bn.scale is not None:
            self.bn.scale.set_value(jnp.asarray(tensors[f"{prefix}.bn.weight"], dtype=param_dtype))
        if self.bn.bias is not None:
            self.bn.bias.set_value(jnp.asarray(tensors[f"{prefix}.bn.bias"], dtype=param_dtype))
        self.bn.mean.set_value(jnp.asarray(tensors[f"{prefix}.bn.running_mean"], dtype=param_dtype))
        self.bn.var.set_value(jnp.asarray(tensors[f"{prefix}.bn.running_var"], dtype=param_dtype))

    def __call__(self, x: jax.Array) -> jax.Array:
        return nnx.relu(self.bn(self.conv(x), use_running_average=True))


class _InceptionA(nnx.Module):
    """Torchvision ``InceptionA`` block."""

    def __init__(
        self, in_channels: int, pool_features: int, *, spec: _LayerSpec, rngs: nnx.Rngs
    ) -> None:
        self.branch1x1 = _BasicConv2d(in_channels, 64, kernel_size=(1, 1), spec=spec, rngs=rngs)
        self.branch5x5_1 = _BasicConv2d(in_channels, 48, kernel_size=(1, 1), spec=spec, rngs=rngs)
        self.branch5x5_2 = _BasicConv2d(
            48, 64, kernel_size=(5, 5), padding=((2, 2), (2, 2)), spec=spec, rngs=rngs
        )
        self.branch3x3dbl_1 = _BasicConv2d(
            in_channels, 64, kernel_size=(1, 1), spec=spec, rngs=rngs
        )
        self.branch3x3dbl_2 = _BasicConv2d(
            64, 96, kernel_size=(3, 3), padding=((1, 1), (1, 1)), spec=spec, rngs=rngs
        )
        self.branch3x3dbl_3 = _BasicConv2d(
            96, 96, kernel_size=(3, 3), padding=((1, 1), (1, 1)), spec=spec, rngs=rngs
        )
        self.branch_pool = _BasicConv2d(
            in_channels, pool_features, kernel_size=(1, 1), spec=spec, rngs=rngs
        )

    def load_from_state(
        self, tensors: dict[str, np.ndarray], prefix: str, *, param_dtype: jnp.dtype
    ) -> None:
        for name in (
            "branch1x1",
            "branch5x5_1",
            "branch5x5_2",
            "branch3x3dbl_1",
            "branch3x3dbl_2",
            "branch3x3dbl_3",
            "branch_pool",
        ):
            getattr(self, name).load_from_state(
                tensors, f"{prefix}.{name}", param_dtype=param_dtype
            )

    def __call__(self, x: jax.Array) -> jax.Array:
        b1 = self.branch1x1(x)
        b5 = self.branch5x5_2(self.branch5x5_1(x))
        b3 = self.branch3x3dbl_3(self.branch3x3dbl_2(self.branch3x3dbl_1(x)))
        bp = self.branch_pool(_avg_pool_2d_count_exclude_pad(x))
        return jnp.concatenate((b1, b5, b3, bp), axis=-1)


class _InceptionB(nnx.Module):
    """Torchvision ``InceptionB`` block."""

    def __init__(self, in_channels: int, *, spec: _LayerSpec, rngs: nnx.Rngs) -> None:
        self.branch3x3 = _BasicConv2d(
            in_channels, 384, kernel_size=(3, 3), strides=(2, 2), spec=spec, rngs=rngs
        )
        self.branch3x3dbl_1 = _BasicConv2d(
            in_channels, 64, kernel_size=(1, 1), spec=spec, rngs=rngs
        )
        self.branch3x3dbl_2 = _BasicConv2d(
            64, 96, kernel_size=(3, 3), padding=((1, 1), (1, 1)), spec=spec, rngs=rngs
        )
        self.branch3x3dbl_3 = _BasicConv2d(
            96, 96, kernel_size=(3, 3), strides=(2, 2), spec=spec, rngs=rngs
        )

    def load_from_state(
        self, tensors: dict[str, np.ndarray], prefix: str, *, param_dtype: jnp.dtype
    ) -> None:
        for name in ("branch3x3", "branch3x3dbl_1", "branch3x3dbl_2", "branch3x3dbl_3"):
            getattr(self, name).load_from_state(
                tensors, f"{prefix}.{name}", param_dtype=param_dtype
            )

    def __call__(self, x: jax.Array) -> jax.Array:
        b3 = self.branch3x3(x)
        bd = self.branch3x3dbl_3(self.branch3x3dbl_2(self.branch3x3dbl_1(x)))
        bp = nnx.max_pool(x, window_shape=(3, 3), strides=(2, 2))
        return jnp.concatenate((b3, bd, bp), axis=-1)


class _InceptionC(nnx.Module):
    """Torchvision ``InceptionC`` block."""

    def __init__(
        self, in_channels: int, channels_7x7: int, *, spec: _LayerSpec, rngs: nnx.Rngs
    ) -> None:
        c7 = channels_7x7
        self.branch1x1 = _BasicConv2d(in_channels, 192, kernel_size=(1, 1), spec=spec, rngs=rngs)
        self.branch7x7_1 = _BasicConv2d(in_channels, c7, kernel_size=(1, 1), spec=spec, rngs=rngs)
        self.branch7x7_2 = _BasicConv2d(
            c7, c7, kernel_size=(1, 7), padding=((0, 0), (3, 3)), spec=spec, rngs=rngs
        )
        self.branch7x7_3 = _BasicConv2d(
            c7, 192, kernel_size=(7, 1), padding=((3, 3), (0, 0)), spec=spec, rngs=rngs
        )
        self.branch7x7dbl_1 = _BasicConv2d(
            in_channels, c7, kernel_size=(1, 1), spec=spec, rngs=rngs
        )
        self.branch7x7dbl_2 = _BasicConv2d(
            c7, c7, kernel_size=(7, 1), padding=((3, 3), (0, 0)), spec=spec, rngs=rngs
        )
        self.branch7x7dbl_3 = _BasicConv2d(
            c7, c7, kernel_size=(1, 7), padding=((0, 0), (3, 3)), spec=spec, rngs=rngs
        )
        self.branch7x7dbl_4 = _BasicConv2d(
            c7, c7, kernel_size=(7, 1), padding=((3, 3), (0, 0)), spec=spec, rngs=rngs
        )
        self.branch7x7dbl_5 = _BasicConv2d(
            c7, 192, kernel_size=(1, 7), padding=((0, 0), (3, 3)), spec=spec, rngs=rngs
        )
        self.branch_pool = _BasicConv2d(in_channels, 192, kernel_size=(1, 1), spec=spec, rngs=rngs)

    def load_from_state(
        self, tensors: dict[str, np.ndarray], prefix: str, *, param_dtype: jnp.dtype
    ) -> None:
        for name in (
            "branch1x1",
            "branch7x7_1",
            "branch7x7_2",
            "branch7x7_3",
            "branch7x7dbl_1",
            "branch7x7dbl_2",
            "branch7x7dbl_3",
            "branch7x7dbl_4",
            "branch7x7dbl_5",
            "branch_pool",
        ):
            getattr(self, name).load_from_state(
                tensors, f"{prefix}.{name}", param_dtype=param_dtype
            )

    def __call__(self, x: jax.Array) -> jax.Array:
        b1 = self.branch1x1(x)
        b7 = self.branch7x7_3(self.branch7x7_2(self.branch7x7_1(x)))
        bd = self.branch7x7dbl_5(
            self.branch7x7dbl_4(self.branch7x7dbl_3(self.branch7x7dbl_2(self.branch7x7dbl_1(x))))
        )
        bp = self.branch_pool(_avg_pool_2d_count_exclude_pad(x))
        return jnp.concatenate((b1, b7, bd, bp), axis=-1)


class _InceptionD(nnx.Module):
    """Torchvision ``InceptionD`` block."""

    def __init__(self, in_channels: int, *, spec: _LayerSpec, rngs: nnx.Rngs) -> None:
        self.branch3x3_1 = _BasicConv2d(in_channels, 192, kernel_size=(1, 1), spec=spec, rngs=rngs)
        self.branch3x3_2 = _BasicConv2d(
            192, 320, kernel_size=(3, 3), strides=(2, 2), spec=spec, rngs=rngs
        )
        self.branch7x7x3_1 = _BasicConv2d(
            in_channels, 192, kernel_size=(1, 1), spec=spec, rngs=rngs
        )
        self.branch7x7x3_2 = _BasicConv2d(
            192, 192, kernel_size=(1, 7), padding=((0, 0), (3, 3)), spec=spec, rngs=rngs
        )
        self.branch7x7x3_3 = _BasicConv2d(
            192, 192, kernel_size=(7, 1), padding=((3, 3), (0, 0)), spec=spec, rngs=rngs
        )
        self.branch7x7x3_4 = _BasicConv2d(
            192, 192, kernel_size=(3, 3), strides=(2, 2), spec=spec, rngs=rngs
        )

    def load_from_state(
        self, tensors: dict[str, np.ndarray], prefix: str, *, param_dtype: jnp.dtype
    ) -> None:
        for name in (
            "branch3x3_1",
            "branch3x3_2",
            "branch7x7x3_1",
            "branch7x7x3_2",
            "branch7x7x3_3",
            "branch7x7x3_4",
        ):
            getattr(self, name).load_from_state(
                tensors, f"{prefix}.{name}", param_dtype=param_dtype
            )

    def __call__(self, x: jax.Array) -> jax.Array:
        b3 = self.branch3x3_2(self.branch3x3_1(x))
        b7 = self.branch7x7x3_4(self.branch7x7x3_3(self.branch7x7x3_2(self.branch7x7x3_1(x))))
        bp = nnx.max_pool(x, window_shape=(3, 3), strides=(2, 2))
        return jnp.concatenate((b3, b7, bp), axis=-1)


class _InceptionE(nnx.Module):
    """FID ``InceptionE`` block (``FIDInceptionE_1`` avg pool or ``FIDInceptionE_2`` max pool)."""

    def __init__(
        self,
        in_channels: int,
        *,
        pool_mode: Literal["avg", "max"] = "avg",
        spec: _LayerSpec,
        rngs: nnx.Rngs,
    ) -> None:
        self._pool_mode = pool_mode
        self.branch1x1 = _BasicConv2d(in_channels, 320, kernel_size=(1, 1), spec=spec, rngs=rngs)
        self.branch3x3_1 = _BasicConv2d(in_channels, 384, kernel_size=(1, 1), spec=spec, rngs=rngs)
        self.branch3x3_2a = _BasicConv2d(
            384, 384, kernel_size=(1, 3), padding=((0, 0), (1, 1)), spec=spec, rngs=rngs
        )
        self.branch3x3_2b = _BasicConv2d(
            384, 384, kernel_size=(3, 1), padding=((1, 1), (0, 0)), spec=spec, rngs=rngs
        )
        self.branch3x3dbl_1 = _BasicConv2d(
            in_channels, 448, kernel_size=(1, 1), spec=spec, rngs=rngs
        )
        self.branch3x3dbl_2 = _BasicConv2d(
            448, 384, kernel_size=(3, 3), padding=((1, 1), (1, 1)), spec=spec, rngs=rngs
        )
        self.branch3x3dbl_3a = _BasicConv2d(
            384, 384, kernel_size=(1, 3), padding=((0, 0), (1, 1)), spec=spec, rngs=rngs
        )
        self.branch3x3dbl_3b = _BasicConv2d(
            384, 384, kernel_size=(3, 1), padding=((1, 1), (0, 0)), spec=spec, rngs=rngs
        )
        self.branch_pool = _BasicConv2d(in_channels, 192, kernel_size=(1, 1), spec=spec, rngs=rngs)

    def load_from_state(
        self, tensors: dict[str, np.ndarray], prefix: str, *, param_dtype: jnp.dtype
    ) -> None:
        for name in (
            "branch1x1",
            "branch3x3_1",
            "branch3x3_2a",
            "branch3x3_2b",
            "branch3x3dbl_1",
            "branch3x3dbl_2",
            "branch3x3dbl_3a",
            "branch3x3dbl_3b",
            "branch_pool",
        ):
            getattr(self, name).load_from_state(
                tensors, f"{prefix}.{name}", param_dtype=param_dtype
            )

    def __call__(self, x: jax.Array) -> jax.Array:
        b1 = self.branch1x1(x)
        b3_in = self.branch3x3_1(x)
        b3 = jnp.concatenate((self.branch3x3_2a(b3_in), self.branch3x3_2b(b3_in)), axis=-1)
        bd_in = self.branch3x3dbl_2(self.branch3x3dbl_1(x))
        bd = jnp.concatenate((self.branch3x3dbl_3a(bd_in), self.branch3x3dbl_3b(bd_in)), axis=-1)
        if self._pool_mode == "max":
            pooled = nnx.max_pool(x, window_shape=(3, 3), strides=(1, 1), padding="SAME")
        else:
            pooled = _avg_pool_2d_count_exclude_pad(x)
        bp = self.branch_pool(pooled)
        return jnp.concatenate((b1, b3, bd, bp), axis=-1)


class InceptionV3Features(nnx.Module):
    """Pretrained TF 2015-12-05 ``fid_inception_v3`` backbone for FID and IS.

    Matches ``mseitzer/pytorch-fid`` (``src/pytorch_fid/inception.py:195-341``)
    and ``matthias-wright/jax-fid``: ``count_include_pad=False`` average pooling
    in ``Mixed_5b..5d``, ``Mixed_6b..6e``, and ``Mixed_7b``; ``3x3`` max pooling
    in ``Mixed_7c``; bilinear resizing with ``antialias=False`` matching
    ``F.interpolate(..., mode="bilinear", align_corners=False)`` (so scores are
    comparable with ``pytorch-fid`` and differ from ``clean-fid`` antialiased
    resizing; Parmar et al., CVPR 2022); and the 1008-class TensorFlow
    classifier head.

    Provides 2048-D ``pool3`` features via :meth:`extract_features` and
    1008-class logits/probabilities via :meth:`predict_logits` and
    :meth:`predict_probabilities`.
    """

    def __init__(
        self,
        *,
        pretrained: bool = True,
        weights_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        rngs: nnx.Rngs | None = None,
        dtype: DTypeLike | None = None,
        param_dtype: DTypeLike | None = None,
        precision: PrecisionLike = jax.lax.Precision.HIGHEST,
    ) -> None:
        """Initialize InceptionV3 feature and classification backbone."""
        spec = _make_layer_spec(dtype, param_dtype, precision)
        init_rngs = _resolve_rngs(rngs, pretrained=pretrained)
        self._dtype = spec.dtype
        self.conv_1a = _BasicConv2d(
            3, 32, kernel_size=(3, 3), strides=(2, 2), spec=spec, rngs=init_rngs
        )
        self.conv_2a = _BasicConv2d(32, 32, kernel_size=(3, 3), spec=spec, rngs=init_rngs)
        self.conv_2b = _BasicConv2d(
            32, 64, kernel_size=(3, 3), padding=((1, 1), (1, 1)), spec=spec, rngs=init_rngs
        )
        self.conv_3b = _BasicConv2d(64, 80, kernel_size=(1, 1), spec=spec, rngs=init_rngs)
        self.conv_4a = _BasicConv2d(80, 192, kernel_size=(3, 3), spec=spec, rngs=init_rngs)
        self.mixed_5b = _InceptionA(192, 32, spec=spec, rngs=init_rngs)
        self.mixed_5c = _InceptionA(256, 64, spec=spec, rngs=init_rngs)
        self.mixed_5d = _InceptionA(288, 64, spec=spec, rngs=init_rngs)
        self.mixed_6a = _InceptionB(288, spec=spec, rngs=init_rngs)
        self.mixed_6b = _InceptionC(768, 128, spec=spec, rngs=init_rngs)
        self.mixed_6c = _InceptionC(768, 160, spec=spec, rngs=init_rngs)
        self.mixed_6d = _InceptionC(768, 160, spec=spec, rngs=init_rngs)
        self.mixed_6e = _InceptionC(768, 192, spec=spec, rngs=init_rngs)
        self.mixed_7a = _InceptionD(768, spec=spec, rngs=init_rngs)
        self.mixed_7b = _InceptionE(1280, pool_mode="avg", spec=spec, rngs=init_rngs)
        self.mixed_7c = _InceptionE(2048, pool_mode="max", spec=spec, rngs=init_rngs)
        self.fc = nnx.Linear(
            2048,
            1008,
            dtype=spec.dtype,
            param_dtype=spec.param_dtype,
            precision=spec.precision,
            rngs=init_rngs,
        )

        if pretrained:
            tensors = load_vision_weight_tensors(
                INCEPTION_V3_WEIGHTS, weights_path=weights_path, cache_dir=cache_dir
            )
            block_map = (
                ("conv_1a", "Conv2d_1a_3x3"),
                ("conv_2a", "Conv2d_2a_3x3"),
                ("conv_2b", "Conv2d_2b_3x3"),
                ("conv_3b", "Conv2d_3b_1x1"),
                ("conv_4a", "Conv2d_4a_3x3"),
                ("mixed_5b", "Mixed_5b"),
                ("mixed_5c", "Mixed_5c"),
                ("mixed_5d", "Mixed_5d"),
                ("mixed_6a", "Mixed_6a"),
                ("mixed_6b", "Mixed_6b"),
                ("mixed_6c", "Mixed_6c"),
                ("mixed_6d", "Mixed_6d"),
                ("mixed_6e", "Mixed_6e"),
                ("mixed_7a", "Mixed_7a"),
                ("mixed_7b", "Mixed_7b"),
                ("mixed_7c", "Mixed_7c"),
            )
            for attr, prefix in block_map:
                getattr(self, attr).load_from_state(tensors, prefix, param_dtype=spec.param_dtype)
            self.fc.kernel.set_value(
                jnp.asarray(np.transpose(tensors["fc.weight"], (1, 0)), dtype=spec.param_dtype)
            )
            if self.fc.bias is not None:
                self.fc.bias.set_value(jnp.asarray(tensors["fc.bias"], dtype=spec.param_dtype))

    def _preprocess(
        self, images: ArrayLike, *, resize: bool, normalize: bool
    ) -> tuple[jax.Array, bool]:
        """Validate, optionally resize to 299x299, and map ``[0, 1]`` to ``[-1, 1]``."""
        x, was_unbatched = _as_batched_rgb(images, self._dtype)
        if resize and (x.shape[1], x.shape[2]) != _INCEPTION_DEFAULT_SIZE:
            # Match pytorch-fid F.interpolate(..., size=(299, 299), mode="bilinear",
            # align_corners=False) with antialias=False so scores match pytorch-fid
            # (they differ from clean-fid antialiased resizing; Parmar et al., CVPR 2022).
            x = jax.image.resize(
                x,
                (x.shape[0], _INCEPTION_DEFAULT_SIZE[0], _INCEPTION_DEFAULT_SIZE[1], _RGB_CHANNELS),
                method="bilinear",
                antialias=False,
            )
        if normalize:
            two = jnp.asarray(2.0, dtype=x.dtype)
            one = jnp.asarray(1.0, dtype=x.dtype)
            x = two * x - one
        return x, was_unbatched

    def _forward_pool3(self, x: jax.Array) -> jax.Array:
        """Run the InceptionV3 trunk through adaptive global average pooling."""
        h = self.conv_2b(self.conv_2a(self.conv_1a(x)))
        h = nnx.max_pool(h, window_shape=(3, 3), strides=(2, 2))
        h = self.conv_4a(self.conv_3b(h))
        h = nnx.max_pool(h, window_shape=(3, 3), strides=(2, 2))
        h = self.mixed_5d(self.mixed_5c(self.mixed_5b(h)))
        h = self.mixed_6e(self.mixed_6d(self.mixed_6c(self.mixed_6b(self.mixed_6a(h)))))
        h = self.mixed_7c(self.mixed_7b(self.mixed_7a(h)))
        return jnp.mean(h, axis=(1, 2))

    def extract_features(
        self,
        images: ArrayLike,
        *,
        resize: bool = True,
        normalize: bool = True,
    ) -> jax.Array:
        """Extract 2048-D ``pool3`` features for FID."""
        x, was_unbatched = self._preprocess(images, resize=resize, normalize=normalize)
        pool3 = self._forward_pool3(x)
        return pool3[0] if was_unbatched else pool3

    def predict_logits(
        self,
        images: ArrayLike,
        *,
        resize: bool = True,
        normalize: bool = True,
    ) -> jax.Array:
        """Compute 1008-class TensorFlow InceptionV3 logits."""
        pool3 = self.extract_features(images, resize=resize, normalize=normalize)
        return self.fc(pool3)

    def predict_probabilities(
        self,
        images: ArrayLike,
        *,
        resize: bool = True,
        normalize: bool = True,
    ) -> jax.Array:
        """Compute 1008-class TensorFlow InceptionV3 softmax probabilities for Inception Score."""
        logits = self.predict_logits(images, resize=resize, normalize=normalize)
        return jax.nn.softmax(logits, axis=-1)

    def __call__(
        self,
        images: ArrayLike,
        *,
        resize: bool = True,
        normalize: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute ``(pool3_features, logits)`` in a single forward pass."""
        pool3 = self.extract_features(images, resize=resize, normalize=normalize)
        return pool3, self.fc(pool3)


def load_lpips_backbone(
    backbone: Literal["alex", "vgg", "squeeze"],
    *,
    pretrained: bool = True,
    weights_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    rngs: nnx.Rngs | None = None,
    dtype: DTypeLike | None = None,
    param_dtype: DTypeLike | None = None,
    precision: PrecisionLike = jax.lax.Precision.HIGHEST,
) -> AlexNetFeatures | VGG16Features | SqueezeNetFeatures:
    """Instantiate one of the three LPIPS vision feature extractors by name.

    Args:
        backbone: ``"alex"``, ``"vgg"``, or ``"squeeze"``.
        pretrained: Whether to load verified ImageNet weights.
        weights_path: Optional local checkpoint path for offline use.
        cache_dir: Optional download cache directory override.
        rngs: Initialization RNGs (required when ``pretrained=False``).
        dtype: Compute dtype (defaults to ``float32``).
        param_dtype: Parameter storage dtype (defaults to ``dtype``).
        precision: Convolution dot precision (defaults to ``Precision.HIGHEST``).

    Returns:
        Configured Flax NNX feature extractor module.

    Raises:
        ValueError: If ``backbone`` is not one of ``"alex"``, ``"vgg"``, or ``"squeeze"``.
    """
    if backbone == "alex":
        return AlexNetFeatures(
            pretrained=pretrained,
            weights_path=weights_path,
            cache_dir=cache_dir,
            rngs=rngs,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
        )
    if backbone == "vgg":
        return VGG16Features(
            pretrained=pretrained,
            weights_path=weights_path,
            cache_dir=cache_dir,
            rngs=rngs,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
        )
    if backbone == "squeeze":
        return SqueezeNetFeatures(
            pretrained=pretrained,
            weights_path=weights_path,
            cache_dir=cache_dir,
            rngs=rngs,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
        )
    raise ValueError(f"Unknown LPIPS backbone {backbone!r}; expected 'alex', 'vgg', or 'squeeze'.")
