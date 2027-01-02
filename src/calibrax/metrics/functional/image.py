"""Image quality metrics -- pure math on pixel arrays.

All metrics in this module are pure mathematical operations on image arrays.
No pretrained models, no neural networks, no external dependencies beyond JAX.

Includes: PSNR, SSIM, MS-SSIM, and Vendi Score.
Registered with ``domain="image"``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import image as jax_image, lax
from jax.typing import ArrayLike, DTypeLike
from substrax.math import eigh, pow2_divisor, working_float_dtype

from calibrax.metrics._utils import _EPSILON, _prepare_arrays, _promote_working_float


# Images are (H, W) for one channel or (H, W, C).
_SINGLE_CHANNEL_NDIM = 2
_MULTICHANNEL_NDIM = 3


def _gaussian_kernel_1d(size: int, sigma: float, *, dtype: DTypeLike = jnp.float32) -> jax.Array:
    """Create 1D Gaussian kernel.

    Args:
        size: Kernel size (should be odd).
        sigma: Standard deviation.
        dtype: Floating dtype for the kernel.

    Returns:
        1D Gaussian kernel array normalized to sum to 1.
    """
    coords = jnp.arange(size, dtype=dtype) - (size - 1) / 2.0
    kernel = jnp.exp(-0.5 * (coords / sigma) ** 2)
    return kernel / jnp.sum(kernel)


def _gaussian_kernel_2d(size: int, sigma: float, *, dtype: DTypeLike = jnp.float32) -> jax.Array:
    """Create 2D Gaussian kernel via outer product.

    Args:
        size: Kernel size (should be odd).
        sigma: Standard deviation.
        dtype: Floating dtype for the kernel.

    Returns:
        2D Gaussian kernel array of shape (size, size).
    """
    k1d = _gaussian_kernel_1d(size, sigma, dtype=dtype)
    return jnp.outer(k1d, k1d)


def _conv2d(image: jax.Array, kernel: jax.Array) -> jax.Array:
    """Apply 2D convolution using JAX's lax.conv.

    Args:
        image: 2D image array of shape (H, W).
        kernel: 2D kernel array of shape (kH, kW).

    Returns:
        Convolved image with same spatial dimensions (via padding).
    """
    # Reshape for lax.conv_general_dilated: (N, C, H, W)
    img = image[None, None, :, :]
    k = kernel[None, None, :, :]
    pad_h = kernel.shape[0] // 2
    pad_w = kernel.shape[1] // 2
    result = jnp.pad(img, ((0, 0), (0, 0), (pad_h, pad_h), (pad_w, pad_w)), mode="edge")

    out = lax.conv_general_dilated(
        result,
        k,
        window_strides=(1, 1),
        padding="VALID",
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
        precision=lax.Precision.HIGHEST,
    )
    return out[0, 0]


def _ssim_single_channel(
    a: jax.Array,
    b: jax.Array,
    *,
    max_val: float | jax.Array,
    filter_size: int,
    filter_sigma: float,
    k1: float,
    k2: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute SSIM components for a single channel.

    Args:
        a: First image, shape (H, W).
        b: Second image, shape (H, W).
        max_val: Maximum pixel value.
        filter_size: Gaussian window size.
        filter_sigma: Gaussian standard deviation.
        k1: Stability constant for luminance.
        k2: Stability constant for contrast.

    Returns:
        Tuple of (ssim_value, contrast_structure, luminance).
    """
    c1 = (k1 * max_val) ** 2
    c2 = (k2 * max_val) ** 2

    kernel = _gaussian_kernel_2d(filter_size, filter_sigma, dtype=a.dtype)

    # ``E[x^2] - E[x]^2`` cancels when the mean is large compared with the spread. A variance does
    # not depend on the origin, so each image is measured from its own mean first: the shifted data
    # of Chan, Golub and LeVeque (The American Statistician 37(3), 1983). What is left is a rounding
    # error of order ``eps * (range / max_val)^2 / k2^2`` in the contrast-structure term, small when
    # ``max_val`` covers the image's range.
    origin_a = lax.stop_gradient(jnp.mean(a))
    origin_b = lax.stop_gradient(jnp.mean(b))
    a = a - origin_a
    b = b - origin_b

    shifted_mu_a = _conv2d(a, kernel)
    shifted_mu_b = _conv2d(b, kernel)
    sigma_a_sq = _conv2d(a**2, kernel) - shifted_mu_a**2
    sigma_b_sq = _conv2d(b**2, kernel) - shifted_mu_b**2
    sigma_ab = _conv2d(a * b, kernel) - shifted_mu_a * shifted_mu_b

    # The luminance term compares the means themselves.
    mu_a = origin_a + shifted_mu_a
    mu_b = origin_b + shifted_mu_b

    # Clamp variances to avoid negative values from numerical errors
    sigma_a_sq = jnp.maximum(sigma_a_sq, 0.0)
    sigma_b_sq = jnp.maximum(sigma_b_sq, 0.0)

    luminance = (2 * mu_a * mu_b + c1) / (mu_a**2 + mu_b**2 + c1)
    contrast_structure = (2 * sigma_ab + c2) / (sigma_a_sq + sigma_b_sq + c2)

    ssim_map = luminance * contrast_structure
    return (
        jnp.mean(ssim_map),
        jnp.mean(contrast_structure),
        jnp.mean(luminance),
    )


def psnr(predictions: ArrayLike, targets: ArrayLike, *, max_val: float = 1.0) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Peak Signal-to-Noise Ratio.

    PSNR = 10 * log10(max_val^2 / MSE). Measured in dB. Higher is better.
    For identical images, returns a very large value (clamped to avoid inf).

    Args:
        predictions: Predicted image array (any shape).
        targets: Ground truth image array (same shape).
        max_val: Maximum pixel value (1.0 for [0,1] range, 255 for uint8).

    Returns:
        PSNR value in dB.

    Examples:
        >>> import jax.numpy as jnp
        >>> img = jnp.ones((8, 8)) * 0.5
        >>> psnr(img, img)  # Very high value (identical images)
        ...

    Raises:
        ValueError: If ``predictions`` and ``targets`` do not have the same shape.
    """
    # The docstring documents one shape for both images.
    predictions, targets = _promote_working_float(*_prepare_arrays(predictions, targets))
    mse_val = jnp.mean((predictions - targets) ** 2)

    # Clamp MSE to avoid inf
    mse_val = jnp.maximum(mse_val, _EPSILON)
    return 10.0 * jnp.log10(max_val**2 / mse_val)


def ssim(
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    max_val: float | jax.Array = 1.0,
    filter_size: int = 11,
    filter_sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
) -> jax.Array:
    """Structural Similarity Index Measure.

    Computes luminance, contrast, and structure similarity using a
    Gaussian window. For multi-channel images, averages across channels.

    Args:
        predictions: Predicted image, shape (H, W) or (H, W, C).
        targets: Ground truth image, same shape.
        max_val: Maximum pixel value, the dynamic range in the stability constants. It may be an
            array, such as a range read from the data under ``jax.jit``.
        filter_size: Gaussian window size (should be odd).
        filter_sigma: Gaussian standard deviation.
        k1: Luminance stability constant.
        k2: Contrast stability constant.

    Returns:
        SSIM value in [-1, 1]. 1.0 = identical images.

    Examples:
        >>> import jax.numpy as jnp
        >>> img = jnp.ones((32, 32)) * 0.5
        >>> ssim(img, img)
        1.0
    """
    pred_arr = jnp.asarray(predictions)
    tgt_arr = jnp.asarray(targets)
    work_dtype = working_float_dtype(pred_arr, tgt_arr)
    predictions = pred_arr.astype(work_dtype)
    targets = tgt_arr.astype(work_dtype)

    if predictions.ndim == _SINGLE_CHANNEL_NDIM:
        val, _, _ = _ssim_single_channel(
            predictions,
            targets,
            max_val=max_val,
            filter_size=filter_size,
            filter_sigma=filter_sigma,
            k1=k1,
            k2=k2,
        )
        return val

    # Multi-channel: vectorize over channel axis with vmap
    def _ssim_for_channel(pred_ch: jax.Array, tgt_ch: jax.Array) -> jax.Array:
        val, _, _ = _ssim_single_channel(
            pred_ch,
            tgt_ch,
            max_val=max_val,
            filter_size=filter_size,
            filter_sigma=filter_sigma,
            k1=k1,
            k2=k2,
        )
        return val

    # Transpose to (C, H, W) for vmap over axis 0
    pred_channels = jnp.moveaxis(predictions, -1, 0)
    tgt_channels = jnp.moveaxis(targets, -1, 0)
    channel_ssims = jax.vmap(_ssim_for_channel)(pred_channels, tgt_channels)
    return jnp.mean(channel_ssims)


def ms_ssim(
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    max_val: float = 1.0,
    power_factors: tuple[float, ...] | None = None,
) -> jax.Array:
    """Multi-Scale Structural Similarity Index.

    Computes SSIM at multiple downsample scales and combines with
    power weights. Requires images large enough for the number of scales.

    Args:
        predictions: Predicted image, shape (H, W) or (H, W, C).
        targets: Ground truth image, same shape.
        max_val: Maximum pixel value.
        power_factors: Weights per scale. Default: (0.0448, 0.2856, 0.3001, 0.2363, 0.1333).

    Returns:
        MS-SSIM value in [0, 1]. 1.0 = identical images.

    Examples:
        >>> import jax.numpy as jnp
        >>> img = jnp.ones((160, 160)) * 0.5
        >>> ms_ssim(img, img)
        1.0
    """
    if power_factors is None:
        power_factors = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)

    pred_arr, tgt_arr = _promote_working_float(jnp.asarray(predictions), jnp.asarray(targets))

    n_scales = len(power_factors)
    is_multichannel = pred_arr.ndim == _MULTICHANNEL_NDIM

    def _ssim_components_for_channel(
        pred_ch: jax.Array, tgt_ch: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        val, cs, _ = _ssim_single_channel(
            pred_ch,
            tgt_ch,
            max_val=max_val,
            filter_size=11,
            filter_sigma=1.5,
            k1=0.01,
            k2=0.03,
        )
        return val, cs

    cs_values = []
    for scale in range(n_scales):
        if is_multichannel:
            pred_channels = jnp.moveaxis(pred_arr, -1, 0)
            tgt_channels = jnp.moveaxis(tgt_arr, -1, 0)
            vals, css = jax.vmap(_ssim_components_for_channel)(pred_channels, tgt_channels)
            ssim_val = jnp.mean(vals)
            cs_val = jnp.mean(css)
        else:
            ssim_val, cs_val, _ = _ssim_single_channel(
                pred_arr,
                tgt_arr,
                max_val=max_val,
                filter_size=11,
                filter_sigma=1.5,
                k1=0.01,
                k2=0.03,
            )

        if scale < n_scales - 1:
            cs_values.append(cs_val)
            # Downsample by 2x
            h, w = pred_arr.shape[0], pred_arr.shape[1]
            new_h, new_w = max(h // 2, 1), max(w // 2, 1)
            if is_multichannel:
                pred_arr = jax_image.resize(
                    pred_arr, (new_h, new_w, pred_arr.shape[2]), method="bilinear"
                )
                tgt_arr = jax_image.resize(
                    tgt_arr, (new_h, new_w, tgt_arr.shape[2]), method="bilinear"
                )
            else:
                pred_arr = jax_image.resize(pred_arr, (new_h, new_w), method="bilinear")
                tgt_arr = jax_image.resize(tgt_arr, (new_h, new_w), method="bilinear")
        else:
            cs_values.append(ssim_val)  # Last scale uses full SSIM

    # Product of contrast-structure raised to power factors
    cs_arr = jnp.asarray(cs_values, dtype=pred_arr.dtype)
    pf_arr = jnp.asarray(power_factors, dtype=pred_arr.dtype)
    return jnp.prod(jnp.maximum(cs_arr, _EPSILON) ** pf_arr)


def vendi_score(similarity_matrix: ArrayLike) -> jax.Array:
    """Vendi Score: diversity measure via eigenvalue entropy.

    Computes exp(entropy of eigenvalues) of a similarity matrix.
    Higher values indicate more diversity.

    Args:
        similarity_matrix: Square similarity matrix of shape (n, n).
            Values should be in [0, 1] with 1 on diagonal.

    Returns:
        Vendi score >= 1.0. Score of 1.0 means all items identical,
        score of n means maximum diversity (all items orthogonal).

    Examples:
        >>> import jax.numpy as jnp
        >>> identity = jnp.eye(3)  # 3 orthogonal items
        >>> vendi_score(identity)  # 3.0
        ...
    """
    sim_raw = jnp.asarray(similarity_matrix)
    dtype = working_float_dtype(sim_raw.dtype)
    sim = sim_raw if sim_raw.dtype == dtype else sim_raw.astype(dtype)
    zero = dtype.type(0.0)
    one = dtype.type(1.0)
    scale = pow2_divisor(jnp.max(jnp.abs(sim)))
    eigenvalues, _ = eigh(sim * (one / scale))

    # Normalize eigenvalues; test != 0 rather than > 0 so NaN propagates instead of returning 1.0.
    eigenvalues = jnp.maximum(eigenvalues, zero)
    total = jnp.sum(eigenvalues)
    nonzero_total = total != zero
    safe_total = jnp.where(nonzero_total, total, one)
    probs = eigenvalues / safe_total

    # Entropy: -sum(p * log(p)) over p != 0 (all finite negatives were clamped to 0 above).
    # The log's argument is guarded so zero eigenvalues of a rank-deficient matrix give a zero
    # gradient rather than 0 * inf = NaN, while NaN stays on the active branch.
    nonzero_prob = probs != zero
    entropy = -jnp.sum(
        jnp.where(nonzero_prob, probs * jnp.log(jnp.where(nonzero_prob, probs, one)), zero)
    )

    return jnp.where(nonzero_total, jnp.exp(entropy), one)
