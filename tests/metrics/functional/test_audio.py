"""Tests for audio quality metrics."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics import MetricRegistry
from calibrax.metrics.functional.audio import (
    mel_cepstral_distortion,
    signal_to_noise_ratio,
    spectral_convergence,
)


def _numpy_reflect_stft_mag(
    signal: np.ndarray, *, n_fft: int = 1024, hop_length: int = 256
) -> np.ndarray:
    """Float64 NumPy reference matching torch.stft(center=True, pad_mode='reflect') framing."""
    x = np.asarray(signal, dtype=np.float64)
    pad = n_fft // 2
    pad_width = [(0, 0)] * (x.ndim - 1) + [(pad, pad)]
    padded = np.pad(x, pad_width, mode="reflect")
    # Periodic Hann window matching torch.hann_window(n_fft, periodic=True) and scipy get_window.
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)
    n_frames = 1 + (padded.shape[-1] - n_fft) // hop_length
    frames = np.stack(
        [padded[..., i * hop_length : i * hop_length + n_fft] * window for i in range(n_frames)],
        axis=-2,
    )
    return np.abs(np.fft.rfft(frames, axis=-1))


def _stft_sc_float64(
    predictions: jax.Array,
    targets: jax.Array,
    *,
    n_fft: int,
    hop_length: int,
) -> jax.Array:
    """Float64 JAX STFT magnitude-spectrogram spectral convergence (torch framing)."""
    _, _, pred_z = jax.scipy.signal.stft(
        predictions,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        boundary="even",
        padded=False,
    )
    _, _, tgt_z = jax.scipy.signal.stft(
        targets,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        boundary="even",
        padded=False,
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

    def test_matches_numpy_reflect_pad_torch_framing_reference(self) -> None:
        rng = np.random.default_rng(154)
        n_samples = 16000
        t = np.arange(n_samples, dtype=np.float64) / 16000.0
        tone_tgt = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        tone_pred = (tone_tgt + 0.1 * rng.standard_normal(n_samples)).astype(np.float32)

        # Linear chirp vs 37-sample delayed chirp: sensitive to reflect vs zero-padded framing.
        chirp_tgt = np.sin(2.0 * np.pi * (200.0 * t + 600.0 * t**2)).astype(np.float32)
        chirp_pred = np.roll(chirp_tgt, 37)

        noise_tgt = rng.standard_normal((2, n_samples)).astype(np.float32)
        noise_pred = rng.standard_normal((2, n_samples)).astype(np.float32)

        for label, pred_np, tgt_np in (
            ("tone vs noisy tone", tone_pred, tone_tgt),
            ("chirp vs 37-sample delayed chirp", chirp_pred, chirp_tgt),
            ("batched noise vs noise", noise_pred, noise_tgt),
        ):
            tgt_mag = _numpy_reflect_stft_mag(tgt_np, n_fft=1024, hop_length=256)
            pred_mag = _numpy_reflect_stft_mag(pred_np, n_fft=1024, hop_length=256)
            per_sample_ref = np.linalg.norm(tgt_mag - pred_mag, axis=(-2, -1)) / np.linalg.norm(
                tgt_mag, axis=(-2, -1)
            )
            expected = float(np.mean(per_sample_ref))

            with jax.enable_x64(True):
                p64 = jnp.asarray(pred_np, dtype=jnp.float64)
                t64 = jnp.asarray(tgt_np, dtype=jnp.float64)
                sc64 = functools.partial(_stft_sc_float64, n_fft=1024, hop_length=256)
                cond = float(mixed_condition_number(sc64, p64, t64))
                got64 = spectral_convergence(p64, t64)
                assert_forward_error(
                    got64,
                    np.asarray(expected, dtype=np.float64),
                    condition=cond,
                    what=f"float64 STFT spectral_convergence ({label})",
                )

            got32 = spectral_convergence(jnp.asarray(pred_np), jnp.asarray(tgt_np))
            assert_forward_error(
                got32,
                np.asarray(expected, dtype=np.float64),
                condition=cond,
                what=f"float32 STFT spectral_convergence ({label})",
            )

    @pytest.mark.parametrize("scale", [0.0, 0.25, 2.5, -1.0])
    def test_analytic_amplitude_scaling_identity(self, scale: float) -> None:
        """|STFT(a * x)| = |a| * |STFT(x)| implies spectral_convergence(a * x, x) == |1 - |a||."""
        rng = np.random.default_rng(155)
        sig_np = rng.standard_normal(4096).astype(np.float32)
        sig = jnp.asarray(sig_np, dtype=jnp.float32)
        pred = jnp.asarray(scale, dtype=jnp.float32) * sig
        expected = abs(1.0 - abs(scale))

        got = spectral_convergence(pred, sig)
        if expected == 0.0:
            assert float(got) == 0.0
        else:
            with jax.enable_x64(True):
                sc64 = functools.partial(_stft_sc_float64, n_fft=1024, hop_length=256)
                cond = float(
                    mixed_condition_number(
                        sc64,
                        jnp.asarray(scale, dtype=jnp.float64)
                        * jnp.asarray(sig_np, dtype=jnp.float64),
                        jnp.asarray(sig_np, dtype=jnp.float64),
                    )
                )
            assert_forward_error(
                got,
                np.asarray(expected, dtype=np.float64),
                condition=cond,
                what=f"spectral_convergence({scale} * x, x) == |1 - |{scale}||",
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

    def test_jit_vmap_scan_grad_strict_promotion_and_float64(self) -> None:
        rng = np.random.default_rng(7)
        preds_np = rng.standard_normal(1024).astype(np.float32)
        targets_np = rng.standard_normal(1024).astype(np.float32)
        preds = jnp.asarray(preds_np, dtype=jnp.float32)
        targets = jnp.asarray(targets_np, dtype=jnp.float32)

        with jax.enable_x64(True):
            p64 = jnp.asarray(preds_np, dtype=jnp.float64)
            t64 = jnp.asarray(targets_np, dtype=jnp.float64)
            pred_mag = _numpy_reflect_stft_mag(preds_np.astype(np.float64))
            tgt_mag = _numpy_reflect_stft_mag(targets_np.astype(np.float64))
            ref64 = np.float64(np.linalg.norm(tgt_mag - pred_mag) / np.linalg.norm(tgt_mag))
            cond = float(
                mixed_condition_number(
                    functools.partial(_stft_sc_float64, n_fft=1024, hop_length=256),
                    p64,
                    t64,
                )
            )
            out64 = spectral_convergence(p64, t64)
            assert out64.dtype == jnp.float64
            assert_forward_error(out64, ref64, condition=cond, what="float64 vs numpy reference")

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
            eager = spectral_convergence(preds, targets)
            jitted = jax.jit(spectral_convergence)(preds, targets)
            assert_forward_error(eager, ref64, condition=cond, what="eager vs float64 reference")
            assert_forward_error(jitted, ref64, condition=cond, what="jit vs float64 reference")

            grad_diff = jax.grad(spectral_convergence)(preds, targets)
            assert bool(jnp.all(jnp.isfinite(grad_diff)))
            assert bool(jnp.any(grad_diff != 0.0))

            # Identical signals have zero gradient without NaN from norm or hypot at 0.
            grad_same = jax.grad(spectral_convergence)(targets, targets)
            assert bool(jnp.all(jnp.isfinite(grad_same)))
            assert float(jnp.max(jnp.abs(grad_same))) == 0.0

            # Scan accumulation over 3 scaled rows (0.5 each -> 1.5 total).
            three_targets = jnp.stack([targets, targets, targets], axis=0)
            three_preds = jnp.float32(0.5) * three_targets

            def _scan_body(
                acc: jax.Array, pair: tuple[jax.Array, jax.Array]
            ) -> tuple[jax.Array, jax.Array]:
                val = spectral_convergence(pair[0], pair[1])
                return acc + val, val

            scan_total, scan_rows = jax.lax.scan(
                _scan_body, jnp.float32(0.0), (three_preds, three_targets)
            )
            assert scan_rows.shape == (3,)
            assert float(scan_total) == 1.5

        # Silent reference row: primal is NaN, gradient is finite and exactly 0.
        silence = jnp.zeros_like(targets)
        grad_silent = jax.grad(spectral_convergence)(preds, silence)
        assert bool(jnp.all(jnp.isfinite(grad_silent)))
        assert float(jnp.max(jnp.abs(grad_silent))) == 0.0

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
