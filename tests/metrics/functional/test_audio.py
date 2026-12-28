"""Tests for audio quality metrics."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.signal import stft as scipy_stft
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics import MetricRegistry
from calibrax.metrics.functional.audio import (
    mel_cepstral_distortion,
    signal_to_noise_ratio,
    spectral_convergence,
)


def _stft_sc_float64(
    predictions: jax.Array,
    targets: jax.Array,
    *,
    n_fft: int,
    hop_length: int,
) -> jax.Array:
    """Float64 JAX STFT magnitude-spectrogram spectral convergence (Arik et al. 2018 Eq. 1)."""
    _, _, pred_z = jax.scipy.signal.stft(
        predictions, window="hann", nperseg=n_fft, noverlap=n_fft - hop_length
    )
    _, _, tgt_z = jax.scipy.signal.stft(
        targets, window="hann", nperseg=n_fft, noverlap=n_fft - hop_length
    )
    pred_mag = jnp.abs(pred_z)
    tgt_mag = jnp.abs(tgt_z)
    diff_norm = jnp.linalg.norm(tgt_mag - pred_mag, axis=(-2, -1))
    tgt_norm = jnp.linalg.norm(tgt_mag, axis=(-2, -1))
    return jnp.mean(diff_norm / tgt_norm)


class TestSpectralConvergence:
    """Tests for STFT-magnitude spectral_convergence (Arik et al. 2018, arXiv:1808.06719)."""

    def test_identical_signals_are_exact_zero(self) -> None:
        sig = jnp.sin(jnp.linspace(0.0, 20.0, 1024, dtype=jnp.float32))
        result = spectral_convergence(sig, sig)
        assert isinstance(result, jax.Array)
        assert result.shape == ()
        assert float(result) == 0.0

    def test_matches_scipy_stft_float64_reference_1d_and_batched(self) -> None:
        rng = np.random.default_rng(154)
        n_fft, hop_length = 512, 128
        ramp = np.where(np.arange(4096) < 2048, 1.0, 3.0).astype(np.float32)
        targets_np = rng.standard_normal((2, 4096)).astype(np.float32)
        preds_np = (ramp * rng.standard_normal((2, 4096))).astype(np.float32)

        # Independent float64 SciPy reference (Arik et al. 2018 Eq. 1).
        _, _, tgt_stft = scipy_stft(
            targets_np.astype(np.float64), window="hann", nperseg=n_fft, noverlap=n_fft - hop_length
        )
        _, _, pred_stft = scipy_stft(
            preds_np.astype(np.float64), window="hann", nperseg=n_fft, noverlap=n_fft - hop_length
        )
        tgt_mag, pred_mag = np.abs(tgt_stft), np.abs(pred_stft)
        per_sample_ref = np.linalg.norm(tgt_mag - pred_mag, axis=(-2, -1)) / np.linalg.norm(
            tgt_mag, axis=(-2, -1)
        )
        expected_1d = float(per_sample_ref[0])
        expected_batch = float(np.mean(per_sample_ref))

        with jax.enable_x64(True):
            p64 = jnp.asarray(preds_np, dtype=jnp.float64)
            t64 = jnp.asarray(targets_np, dtype=jnp.float64)
            sc64 = functools.partial(_stft_sc_float64, n_fft=n_fft, hop_length=hop_length)
            cond_1d = float(mixed_condition_number(sc64, p64[0], t64[0]))
            cond_batch = float(mixed_condition_number(sc64, p64, t64))

        preds, targets = jnp.asarray(preds_np), jnp.asarray(targets_np)
        got_1d = spectral_convergence(preds[0], targets[0], n_fft=n_fft, hop_length=hop_length)
        got_batch = spectral_convergence(preds, targets, n_fft=n_fft, hop_length=hop_length)

        assert_forward_error(
            got_1d,
            np.asarray(expected_1d, dtype=np.float64),
            condition=cond_1d,
            what="1D STFT spectral_convergence",
        )
        assert_forward_error(
            got_batch,
            np.asarray(expected_batch, dtype=np.float64),
            condition=cond_batch,
            what="batched STFT spectral_convergence",
        )

    def test_silent_reference_returns_nan_and_quiet_reference_returns_exact_one(self) -> None:
        t = jnp.arange(2048, dtype=jnp.float32) / 16000.0
        tone = jnp.sin(2.0 * jnp.pi * 440.0 * t)
        silence = jnp.zeros_like(tone)

        assert bool(jnp.isnan(spectral_convergence(silence, silence)))
        assert bool(jnp.isnan(spectral_convergence(tone, silence)))

        # Silent prediction against a nonzero reference has exact spectral convergence 1.0.
        # 1e-6 catches any additive epsilon in the denominator; 1e-30 catches float32 square underflow.
        for scale in (1e-6, 1e-30):
            quiet_ref = jnp.asarray(scale, dtype=jnp.float32) * tone
            got = spectral_convergence(silence, quiet_ref)
            assert float(got) == 1.0, f"expected exact 1.0 at scale={scale}, got {float(got)}"

    def test_batch_propagates_nan_while_vmap_exposes_per_sample(self) -> None:
        t = jnp.arange(1024, dtype=jnp.float32) / 16000.0
        tone = jnp.sin(2.0 * jnp.pi * 440.0 * t)
        silence = jnp.zeros_like(tone)

        preds = jnp.stack([silence, tone], axis=0)
        targets = jnp.stack([tone, silence], axis=0)

        assert bool(jnp.isnan(spectral_convergence(preds, targets)))
        per_sample = jax.vmap(spectral_convergence)(preds, targets)
        assert per_sample.shape == (2,)
        assert float(per_sample[0]) == 1.0
        assert bool(jnp.isnan(per_sample[1]))

    def test_jit_vmap_grad_strict_promotion_and_float64(self) -> None:
        rng = np.random.default_rng(7)
        preds = jnp.asarray(rng.standard_normal(1024), dtype=jnp.float32)
        targets = jnp.asarray(rng.standard_normal(1024), dtype=jnp.float32)

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
            eager = spectral_convergence(preds, targets)
            jitted = jax.jit(spectral_convergence)(preds, targets)
            assert_forward_error(
                jitted, np.asarray(eager, dtype=np.float64), condition=1.0, what="jit parity"
            )

            grad_diff = jax.grad(spectral_convergence)(preds, targets)
            assert bool(jnp.all(jnp.isfinite(grad_diff)))
            assert bool(jnp.any(grad_diff != 0.0))

            # Identical signals have zero gradient without NaN from norm or hypot at 0.
            grad_same = jax.grad(spectral_convergence)(targets, targets)
            assert bool(jnp.all(jnp.isfinite(grad_same)))
            assert float(jnp.max(jnp.abs(grad_same))) == 0.0

        with jax.enable_x64(True):
            p64 = jnp.asarray(np.asarray(preds), dtype=jnp.float64)
            t64 = jnp.asarray(np.asarray(targets), dtype=jnp.float64)
            out64 = spectral_convergence(p64, t64)
            assert out64.dtype == jnp.float64

    def test_invalid_stft_parameters_and_short_signals_raise(self) -> None:
        sig = jnp.ones(16, dtype=jnp.float32)
        with pytest.raises(ValueError, match="at least n_fft"):
            spectral_convergence(sig, sig, n_fft=32)
        with pytest.raises(ValueError, match="n_fft"):
            spectral_convergence(sig, sig, n_fft=1)
        with pytest.raises(ValueError, match="hop_length"):
            spectral_convergence(sig, sig, n_fft=8, hop_length=16)
        with pytest.raises(ValueError, match="at least 1D"):
            spectral_convergence(jnp.asarray(1.0), jnp.asarray(1.0), n_fft=2)
        with pytest.raises(TypeError, match="n_fft"):
            spectral_convergence(sig, sig, n_fft=True)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="hop_length"):
            spectral_convergence(sig, sig, n_fft=8, hop_length=2.5)  # type: ignore[arg-type]

    def test_registry_marks_spectral_convergence_asymmetric(self) -> None:
        entry = MetricRegistry().get("spectral_convergence")
        assert entry.properties.is_symmetric is False


class TestMelCepstralDistortion:
    """Tests for mel_cepstral_distortion."""

    def test_identical_signals(self) -> None:
        sig = jnp.sin(jnp.linspace(0, 10, 256))
        result = mel_cepstral_distortion(sig, sig)
        assert result == pytest.approx(0.0, abs=0.1)

    def test_different_signals(self) -> None:
        a = jnp.sin(jnp.linspace(0, 10, 256))
        b = jnp.cos(jnp.linspace(0, 10, 256))
        result = mel_cepstral_distortion(a, b)
        assert result > 0.0

    def test_returns_jax_scalar(self) -> None:
        sig = jnp.ones(128)
        result = mel_cepstral_distortion(sig, sig)
        assert isinstance(result, jax.Array)


class TestSignalToNoiseRatio:
    """Tests for signal_to_noise_ratio."""

    def test_no_noise(self) -> None:
        signal = jnp.ones(100)
        noise = jnp.ones(100) * 1e-4
        result = signal_to_noise_ratio(signal, noise)
        assert result > 70  # High SNR

    def test_equal_power(self) -> None:
        signal = jnp.ones(100)
        noise = jnp.ones(100)
        result = signal_to_noise_ratio(signal, noise)
        assert result == pytest.approx(0.0, abs=0.1)

    def test_returns_jax_scalar(self) -> None:
        signal = jnp.ones(10)
        noise = jnp.ones(10) * 0.5
        result = signal_to_noise_ratio(signal, noise)
        assert isinstance(result, jax.Array)


class TestAudioMetricRegistration:
    """Tests for audio metric registration."""

    def test_all_registered(self) -> None:
        registry = MetricRegistry()
        expected = [
            "spectral_convergence",
            "mel_cepstral_distortion",
            "signal_to_noise_ratio",
        ]
        for name in expected:
            assert registry.has(name), f"Metric '{name}' not registered"

    def test_audio_domain(self) -> None:
        registry = MetricRegistry()
        audio_metrics = registry.list_by_domain("audio")
        assert len(audio_metrics) == 3
