"""Audio quality metrics -- FFT-based, pure math.

All metrics are pure mathematical operations on audio signal arrays.
No pretrained models, no external audio processing libraries.

Includes: spectral_convergence, log_spectral_distance, mel_cepstral_distortion,
signal_to_noise_ratio. Registered with ``domain="audio"``.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.signal import stft as jax_stft
from jax.typing import ArrayLike
from substrax.math import pow2_divisor, safe_hypot, scaled_norm
from substrax.validation import validate_positive_int

from calibrax.metrics._utils import (
    _EPSILON,
    _prepare_arrays,
    _promote_working_float,
    relative_l2_norm_ratio,
)


_DEFAULT_STFT_N_FFT = 1024
_MIN_STFT_N_FFT = 2
_DEFAULT_LSD_TOP_DB = 80.0


def _stft_magnitude_pair(  # noqa: DOC502, DOC503  # raised by _prepare_arrays / validate_positive_int
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    n_fft: int,
    hop_length: int | None,
    window: str,
    metric_name: str,
) -> tuple[jax.Array, jax.Array, bool]:
    """Validate audio waveform inputs and compute reflect-padded STFT magnitudes.

    Uses ``boundary="even"`` and ``padded=False`` to match
    ``torch.stft(..., center=True, pad_mode="reflect")`` framing, and computes
    magnitudes with :func:`substrax.math.safe_hypot` so large or tiny
    spectrograms avoid squaring overflow and zero-bin gradients remain finite.

    Args:
        predictions: Predicted real waveform array of shape ``(..., length)``.
        targets: Target real waveform array matching ``predictions.shape``.
        n_fft: FFT frame size (at least ``2``).
        hop_length: Hop size in ``[1, n_fft]``, or ``None`` for ``max(1, n_fft // 4)``.
        window: Window name accepted by ``jax.scipy.signal.stft``.
        metric_name: Calling metric name used in error messages.

    Returns:
        Tuple ``(pred_mag, tgt_mag, is_1d)`` where magnitudes have shape
        ``(..., n_freq, n_frames)``.

    Raises:
        TypeError: If ``n_fft`` or ``hop_length`` is not a plain integer.
        ValueError: If inputs differ in shape, are 0-dimensional, are shorter
            than ``n_fft``, or have invalid STFT parameters.
    """
    pred_raw, tgt_raw = _prepare_arrays(predictions, targets)
    n_fft_int = validate_positive_int(n_fft, "n_fft")
    if n_fft_int < _MIN_STFT_N_FFT:
        msg = f"n_fft must be at least {_MIN_STFT_N_FFT}, got {n_fft_int}"
        raise ValueError(msg)
    hop_int = (
        max(1, n_fft_int // 4)
        if hop_length is None
        else validate_positive_int(hop_length, "hop_length")
    )
    if hop_int > n_fft_int:
        msg = f"hop_length ({hop_int}) must be <= n_fft ({n_fft_int})"
        raise ValueError(msg)
    if pred_raw.ndim == 0:
        msg = f"{metric_name} requires at least 1D signal arrays, got 0D"
        raise ValueError(msg)
    if pred_raw.shape[-1] < n_fft_int:
        msg = f"signal length ({pred_raw.shape[-1]}) must be at least n_fft ({n_fft_int})"
        raise ValueError(msg)

    pred, target = _promote_working_float(pred_raw, tgt_raw)
    # Rescale both waveforms by one shared power-of-two per signal before STFT so
    # FFT frame sums (up to n_fft terms) cannot overflow near finfo.max. Both
    # callers are scale-invariant ratios, so the common factor cancels exactly.
    wave_peak = jnp.maximum(
        jnp.max(jnp.abs(pred), axis=-1, keepdims=True),
        jnp.max(jnp.abs(target), axis=-1, keepdims=True),
    )
    inv_wave_divisor = pred.dtype.type(1.0) / pow2_divisor(wave_peak)
    pred_scaled = pred * inv_wave_divisor
    target_scaled = target * inv_wave_divisor

    noverlap = n_fft_int - hop_int
    _, _, pred_stft = jax_stft(
        pred_scaled,
        window=window,
        nperseg=n_fft_int,
        noverlap=noverlap,
        boundary="even",
        padded=False,
    )
    _, _, tgt_stft = jax_stft(
        target_scaled,
        window=window,
        nperseg=n_fft_int,
        noverlap=noverlap,
        boundary="even",
        padded=False,
    )

    pred_mag = safe_hypot(jnp.real(pred_stft), jnp.imag(pred_stft))
    tgt_mag = safe_hypot(jnp.real(tgt_stft), jnp.imag(tgt_stft))
    # Frames with identical samples share one magnitude: separately compiled STFTs of equal
    # inputs may differ in the last bit, and the per-frame norm turns that into a unit gradient.
    pad = n_fft_int // 2
    batch_dims = pred.ndim - 1
    differs = jnp.pad(pred != target, ((0, 0),) * batch_dims + ((pad, pad),), mode="reflect")
    ones = (1,) * batch_dims
    frame_differs = jax.lax.reduce_window(
        differs, False, jax.lax.bitwise_or, (*ones, n_fft_int), (*ones, hop_int), "VALID"
    )
    pred_mag = jnp.where(frame_differs[..., None, :], pred_mag, tgt_mag)
    return pred_mag, tgt_mag, pred.ndim == 1


def spectral_convergence(  # noqa: DOC502, DOC503  # raised by _stft_magnitude_pair
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    n_fft: int = _DEFAULT_STFT_N_FFT,
    hop_length: int | None = None,
    window: str = "hann",
) -> jax.Array:
    """STFT-magnitude spectral convergence between predicted and target waveforms.

    Computes the Frobenius-norm ratio over short-time Fourier transform (STFT)
    magnitude spectrograms (Arik et al. 2018, *Fast Spectrogram Inversion using
    Multi-head Convolutional Neural Networks*, arXiv:1808.06719, Eq. 1):

    ``|| |STFT(targets)| - |STFT(predictions)| ||_F / || |STFT(targets)| ||_F``.

    The defaults (``n_fft=1024``, ``hop_length=256``, periodic ``"hann"`` window,
    reflect-padded ``boundary="even"`` and ``padded=False``) match ``auraloss``
    ``STFTLoss`` (``fft_size=1024``, ``hop_size=256``, ``win_length=1024``) and
    the ``torch.stft(..., center=True, pad_mode="reflect")`` framing used by
    ``auraloss`` and ``ParallelWaveGAN`` ``SpectralConvergenceLoss``.

    Unlike ``auraloss`` and ``ParallelWaveGAN``, which clamp squared magnitudes
    at ``1e-8`` / ``1e-7`` and therefore return a finite value on silent
    references, this metric read-out intentionally returns ``NaN`` when the
    reference spectrogram norm is zero (matching Calibrax's rule for undefined
    statistics). Both Frobenius norms are evaluated via
    :func:`substrax.math.scaled_norm_ratio` on the halved magnitude difference
    so large or tiny spectrograms stay finite and zero references return ``NaN``
    with finite zero gradient. For batched
    inputs of shape ``(..., length)``, per-signal ratios are averaged with
    :func:`jax.numpy.mean` so any silent reference propagates ``NaN``; use
    :func:`jax.vmap` for per-signal values.

    Args:
        predictions: Predicted real waveform array of shape ``(..., length)``
            with ``length >= n_fft``.
        targets: Target real waveform array matching ``predictions.shape``.
        n_fft: FFT frame size for ``jax.scipy.signal.stft`` (at least ``2``).
        hop_length: Hop size between adjacent STFT frames in ``[1, n_fft]``.
            Defaults to ``max(1, n_fft // 4)`` (``256`` when ``n_fft=1024``).
        window: Window name accepted by ``jax.scipy.signal.stft``.

    Returns:
        Scalar spectral convergence ratio as a JAX array. Lower is better;
        ``0.0`` indicates identical magnitude spectrograms, ``NaN`` indicates a
        zero-energy reference spectrogram.

    Examples:
        >>> import jax.numpy as jnp
        >>> sig = jnp.sin(jnp.linspace(0, 20, 1024))
        >>> spectral_convergence(sig, sig)
        Array(0., dtype=float32)

    Raises:
        TypeError: If ``n_fft`` or ``hop_length`` is not a plain integer.
        ValueError: If ``predictions`` and ``targets`` differ in shape, are
            0-dimensional, have ``length < n_fft``, or STFT parameters are invalid.
    """
    pred_mag, tgt_mag, is_1d = _stft_magnitude_pair(
        predictions,
        targets,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        metric_name="spectral_convergence",
    )
    per_signal = relative_l2_norm_ratio(pred_mag, tgt_mag, axis=(-2, -1))
    return per_signal if is_1d else jnp.mean(per_signal)


def log_spectral_distance(  # noqa: DOC502, DOC503  # raised by _stft_magnitude_pair
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    n_fft: int = _DEFAULT_STFT_N_FFT,
    hop_length: int | None = None,
    window: str = "hann",
    top_db: float = _DEFAULT_LSD_TOP_DB,
) -> jax.Array:
    """Short-time L2 log-spectral distance (LSD) in decibels (dB).

    Computes the mean over STFT frames of the per-frame root-mean-square log
    power-spectrum difference in decibels (Gray & Markel 1976, *Distance
    measures for speech processing*):

    ``mean_t sqrt(mean_f (20 * (log10(M_t) - log10(M_p)))^2)``,

    where ``M_p`` and ``M_t`` are the reflect-padded STFT magnitude spectrograms
    computed by the same helper and defaults as :func:`spectral_convergence`
    (``n_fft=1024``, ``hop_length=256``, periodic ``"hann"`` window,
    ``boundary="even"``, ``padded=False``).

    To remain both symmetric in ``(predictions, targets)`` and invariant to a
    common amplitude scale factor (unlike fixed absolute floors), the shared
    STFT helper rescales both waveforms per signal by
    :func:`substrax.math.pow2_divisor` of their joint waveform peak before
    taking the STFT (preventing FFT sum overflow near ``finfo.max``), and
    spectrogram magnitudes are normalised by their joint peak ``peak`` before
    clamping quiet bins to ``10^(-top_db / 20)`` (following the relative peak
    floor of ``librosa.power_to_db(ref=max, top_db=80)``). ``top_db`` values
    whose floor falls below ``finfo(dtype).tiny`` are refused with a
    ``ValueError``. Per-frame RMS uses :func:`substrax.math.scaled_norm` so
    identical frames produce exact ``0.0`` value and finite ``0.0`` gradient.

    Silent-signal rules:
    - **Two silent signals** (``peak == 0``): returns exact ``0.0`` dB with
      exact ``0.0`` gradient.
    - **One silent signal**: ``peak`` is the nonzero signal's spectrogram peak,
      the silent signal sits at the relative floor ``-top_db`` below ``peak``,
      and the distance is finite, symmetric, and in ``(0, top_db]`` dB.

    For batched inputs of shape ``(..., length)``, per-signal distances are
    averaged with :func:`jax.numpy.mean`; use :func:`jax.vmap` for per-signal
    values.

    Args:
        predictions: Predicted real waveform array of shape ``(..., length)``
            with ``length >= n_fft``.
        targets: Target real waveform array matching ``predictions.shape``.
        n_fft: FFT frame size for ``jax.scipy.signal.stft`` (at least ``2``).
        hop_length: Hop size between adjacent STFT frames in ``[1, n_fft]``.
            Defaults to ``max(1, n_fft // 4)`` (``256`` when ``n_fft=1024``).
        window: Window name accepted by ``jax.scipy.signal.stft``.
        top_db: Positive finite dynamic range in decibels below the joint
            spectrogram peak for clamping quiet bins (default ``80.0`` dB).

    Returns:
        Scalar log-spectral distance in decibels (dB) as a JAX array. Lower is
        better; ``0.0`` indicates identical magnitude spectrograms.

    Examples:
        >>> import jax.numpy as jnp
        >>> sig = jnp.sin(jnp.linspace(0, 20, 1024))
        >>> log_spectral_distance(sig, sig)
        Array(0., dtype=float32)

    Raises:
        TypeError: If ``n_fft`` or ``hop_length`` is not a plain integer, or
            ``top_db`` is not a real number.
        ValueError: If ``predictions`` and ``targets`` differ in shape, are
            0-dimensional, have ``length < n_fft``, ``top_db`` is non-positive
            or non-finite, or STFT parameters are invalid.
    """
    if isinstance(top_db, bool) or not isinstance(top_db, (int, float)):
        msg = f"top_db must be a real number, got {type(top_db).__name__}"
        raise TypeError(msg)
    top_db_float = float(top_db)
    if not math.isfinite(top_db_float) or top_db_float <= 0.0:
        msg = f"top_db must be positive and finite, got {top_db}"
        raise ValueError(msg)

    pred_mag, tgt_mag, is_1d = _stft_magnitude_pair(
        predictions,
        targets,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        metric_name="log_spectral_distance",
    )
    dtype = pred_mag.dtype
    tiny = float(jnp.finfo(dtype).tiny)
    max_top_db = -20.0 * math.log10(tiny)
    floor_scalar = float(np.asarray(10.0 ** (-top_db_float / 20.0), dtype=dtype))
    if top_db_float > max_top_db or floor_scalar < tiny:
        msg = (
            f"top_db ({top_db}) exceeds the representable dynamic range "
            f"{max_top_db:.2f} dB for {dtype} (floor below finfo.tiny)"
        )
        raise ValueError(msg)

    peak = jnp.maximum(
        jnp.max(pred_mag, axis=(-2, -1), keepdims=True),
        jnp.max(tgt_mag, axis=(-2, -1), keepdims=True),
    )
    zero = jnp.asarray(0.0, dtype=dtype)
    both_silent = peak == zero
    safe_peak = jnp.where(both_silent, jnp.ones_like(peak), peak)
    # Normalise both spectrograms by their joint peak so the relative floor
    # 10^(-top_db / 20) stays >= finfo.tiny across all representable top_db.
    floor = jnp.asarray(floor_scalar, dtype=dtype)
    pred_clamped = jnp.maximum(pred_mag / safe_peak, floor)
    tgt_clamped = jnp.maximum(tgt_mag / safe_peak, floor)
    diff_db = jnp.asarray(20.0, dtype=dtype) * (jnp.log10(tgt_clamped) - jnp.log10(pred_clamped))
    diff_db = jnp.where(both_silent | (tgt_clamped == pred_clamped), zero, diff_db)

    inv_sqrt_n_freq = jnp.asarray(1.0 / math.sqrt(diff_db.shape[-2]), dtype=dtype)
    per_frame = scaled_norm(diff_db, axis=-2) * inv_sqrt_n_freq
    per_signal = jnp.mean(per_frame, axis=-1)
    return per_signal if is_1d else jnp.mean(per_signal)


def mel_cepstral_distortion(  # noqa: DOC502  # raised by _prepare_arrays
    predictions: ArrayLike, targets: ArrayLike, *, num_mels: int = 80
) -> jax.Array:
    """Mel Cepstral Distortion between two signals.

    Computes (10/ln(10)) * sqrt(2 * sum((c_pred - c_tgt)^2)) on
    cepstral coefficients derived from the signal spectra.

    Args:
        predictions: Predicted signal array, shape (n,).
        targets: Target signal array, shape (n,).
        num_mels: Number of mel-frequency coefficients to use.

    Returns:
        MCD value in dB. Lower is better. 0.0 = identical signals.

    Examples:
        >>> import jax.numpy as jnp
        >>> sig = jnp.sin(jnp.linspace(0, 10, 256))
        >>> mel_cepstral_distortion(sig, sig)
        0.0

    Raises:
        ValueError: If ``predictions`` and ``targets`` do not have the same shape.
    """
    # Two signals over the same frames. Without this the mismatch surfaces from inside
    # the mel filterbank, which reports its own shapes rather than the ones passed in.
    predictions, targets = _promote_working_float(*_prepare_arrays(predictions, targets))

    # Compute magnitude spectra
    spec_pred = jnp.abs(jnp.fft.rfft(predictions))
    spec_tgt = jnp.abs(jnp.fft.rfft(targets))

    # Log magnitude spectra
    log_pred = jnp.log(spec_pred + _EPSILON)
    log_tgt = jnp.log(spec_tgt + _EPSILON)

    # Cepstral coefficients via inverse FFT (simplified DCT)
    cep_pred = jnp.fft.irfft(log_pred)[:num_mels]
    cep_tgt = jnp.fft.irfft(log_tgt)[:num_mels]

    # MCD formula
    diff_sq = jnp.sum((cep_pred - cep_tgt) ** 2)
    return (10.0 / jnp.log(10.0)) * jnp.sqrt(2.0 * diff_sq + _EPSILON)


def signal_to_noise_ratio(signal: ArrayLike, noise: ArrayLike) -> jax.Array:
    """Signal-to-Noise Ratio in dB.

    SNR = 10 * log10(|signal|^2 / |noise|^2).

    Returns ``+inf`` when ``noise`` is identically zero and ``signal`` is finite
    and non-zero, ``-inf`` when ``signal`` is identically zero and ``noise`` is
    finite and non-zero, and ``NaN`` when both are zero or either input contains
    ``NaN`` or ``Inf``.

    Args:
        signal: Clean signal array.
        noise: Noise signal array (same shape as signal).

    Returns:
        SNR value in dB. Higher is better.

    Examples:
        >>> import jax.numpy as jnp
        >>> signal = jnp.ones(100)
        >>> noise = jnp.ones(100) * 0.01
        >>> signal_to_noise_ratio(signal, noise)  # ~40 dB
        ...
    """
    sig_raw, noise_raw = _prepare_arrays(signal, noise)
    sig, n_arr = _promote_working_float(sig_raw, noise_raw)
    dtype = sig.dtype
    zero = dtype.type(0.0)
    one = dtype.type(1.0)
    d_sig = pow2_divisor(jnp.max(jnp.abs(sig)))
    d_noise = pow2_divisor(jnp.max(jnp.abs(n_arr)))
    _, exp_sig = jnp.frexp(d_sig)
    _, exp_noise = jnp.frexp(d_noise)
    sig_power = jnp.mean(jnp.square(sig * (one / d_sig)))
    noise_power = jnp.mean(jnp.square(n_arr * (one / d_noise)))
    # (p - p) is 0 for finite p and NaN for NaN/Inf, propagating non-finite inputs cleanly
    # without calling jnp.isfinite. Testing != 0 keeps NaN/Inf off the exact-zero branches.
    sig_nan_guard = sig_power - sig_power
    noise_nan_guard = noise_power - noise_power
    sig_nonzero = sig_power != zero
    noise_nonzero = noise_power != zero
    safe_sig = jnp.where(sig_nonzero, sig_power, one)
    safe_noise = jnp.where(noise_nonzero, noise_power, one)
    log10_2 = jnp.log10(dtype.type(2.0))
    finite_snr = (
        dtype.type(10.0) * (jnp.log10(safe_sig) - jnp.log10(safe_noise))
        + dtype.type(20.0) * log10_2 * (exp_sig - exp_noise).astype(dtype)
        + sig_nan_guard
        + noise_nan_guard
    )
    zero_noise = jnp.where(
        sig_nonzero,
        jnp.asarray(jnp.inf, dtype=dtype) + sig_nan_guard,
        jnp.asarray(jnp.nan, dtype=dtype),
    )
    zero_sig = jnp.asarray(-jnp.inf, dtype=dtype) + noise_nan_guard
    return jnp.where(noise_nonzero, jnp.where(sig_nonzero, finite_snr, zero_sig), zero_noise)
