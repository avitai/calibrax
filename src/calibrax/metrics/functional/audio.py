"""Audio quality metrics -- FFT-based, pure math.

All metrics are pure mathematical operations on audio signal arrays.
No pretrained models, no external audio processing libraries.

Includes: spectral_convergence, mel_cepstral_distortion, signal_to_noise_ratio.
Registered with ``domain="audio"``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.signal import stft as jax_stft
from jax.typing import ArrayLike
from substrax.math import safe_hypot, scaled_norm
from substrax.solver import nan_when_false
from substrax.validation import validate_positive_int

from calibrax.metrics._utils import _EPSILON, _prepare_arrays, _promote_working_float


_DEFAULT_STFT_N_FFT = 1024
_MIN_STFT_N_FFT = 2


def spectral_convergence(  # noqa: DOC502, DOC503  # raised by _prepare_arrays / validate_positive_int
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
    Multi-head Convolutional Neural Networks*, arXiv:1808.06719, Eq. 1;
    ``auraloss`` ``SpectralConvergenceLoss``; ``ParallelWaveGAN``
    ``SpectralConvergenceLoss``):

    ``|| |STFT(targets)| - |STFT(predictions)| ||_F / || |STFT(targets)| ||_F``.

    Both spectrogram magnitudes (via :func:`substrax.math.safe_hypot`) and
    Frobenius norms (via :func:`substrax.math.scaled_norm`) are evaluated without
    additive epsilon bias or intermediate square overflow/underflow. Returns
    ``NaN`` when the reference spectrogram norm is zero. For batched inputs of
    shape ``(..., length)``, per-signal ratios are averaged with
    :func:`jax.numpy.mean` so any silent reference propagates ``NaN``; use
    :func:`jax.vmap` for per-signal values.

    Args:
        predictions: Predicted real waveform array of shape ``(..., length)``
            with ``length >= n_fft``.
        targets: Target real waveform array matching ``predictions.shape``.
        n_fft: FFT frame size for ``jax.scipy.signal.stft`` (at least ``2``).
        hop_length: Hop size between adjacent STFT frames in ``[1, n_fft]``.
            Defaults to ``max(1, n_fft // 4)``.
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
        msg = "spectral_convergence requires at least 1D signal arrays, got 0D"
        raise ValueError(msg)
    if pred_raw.shape[-1] < n_fft_int:
        msg = f"signal length ({pred_raw.shape[-1]}) must be at least n_fft ({n_fft_int})"
        raise ValueError(msg)

    pred, target = _promote_working_float(pred_raw, tgt_raw)
    noverlap = n_fft_int - hop_int
    _, _, pred_stft = jax_stft(pred, window=window, nperseg=n_fft_int, noverlap=noverlap)
    _, _, tgt_stft = jax_stft(target, window=window, nperseg=n_fft_int, noverlap=noverlap)

    pred_mag = safe_hypot(jnp.real(pred_stft), jnp.imag(pred_stft))
    tgt_mag = safe_hypot(jnp.real(tgt_stft), jnp.imag(tgt_stft))

    diff_norm = scaled_norm(tgt_mag - pred_mag, axis=(-2, -1))
    tgt_norm = scaled_norm(tgt_mag, axis=(-2, -1))

    is_zero = tgt_norm == jnp.zeros((), dtype=tgt_norm.dtype)
    safe_denom = jnp.where(is_zero, jnp.ones_like(tgt_norm), tgt_norm)
    per_signal = nan_when_false(~is_zero, diff_norm / safe_denom)
    return per_signal if pred.ndim == 1 else jnp.mean(per_signal)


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
    predictions, targets = _prepare_arrays(predictions, targets, dtype=jnp.float32)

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
    signal = jnp.asarray(signal, dtype=jnp.float32)
    noise = jnp.asarray(noise, dtype=jnp.float32)

    signal_power = jnp.mean(signal**2)
    noise_power = jnp.mean(noise**2)

    return 10.0 * jnp.log10(signal_power / (noise_power + _EPSILON))
