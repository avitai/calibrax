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
    log_spectral_distance,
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


def _stft_lsd_float64(
    predictions: jax.Array,
    targets: jax.Array,
    *,
    n_fft: int,
    hop_length: int,
    top_db: float = 80.0,
) -> jax.Array:
    """Float64 JAX STFT log-spectral distance reference (symmetric peak floor, dB)."""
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
    peak = jnp.maximum(
        jnp.max(pred_mag, axis=(-2, -1), keepdims=True),
        jnp.max(tgt_mag, axis=(-2, -1), keepdims=True),
    )
    floor = peak * jnp.asarray(10.0 ** (-top_db / 20.0), dtype=pred_mag.dtype)
    diff_db = jnp.asarray(20.0, dtype=pred_mag.dtype) * (
        jnp.log10(jnp.maximum(tgt_mag, floor)) - jnp.log10(jnp.maximum(pred_mag, floor))
    )
    per_frame = jnp.sqrt(jnp.mean(diff_db * diff_db, axis=-2))
    return jnp.mean(per_frame)


def _numpy_reflect_lsd_float64(
    predictions: np.ndarray,
    targets: np.ndarray,
    *,
    n_fft: int = 1024,
    hop_length: int = 256,
    top_db: float = 80.0,
) -> float:
    """Independent float64 NumPy reference for STFT log-spectral distance in dB."""
    pred_mag = _numpy_reflect_stft_mag(predictions, n_fft=n_fft, hop_length=hop_length)
    tgt_mag = _numpy_reflect_stft_mag(targets, n_fft=n_fft, hop_length=hop_length)
    peak = np.maximum(
        np.max(pred_mag, axis=(-2, -1), keepdims=True),
        np.max(tgt_mag, axis=(-2, -1), keepdims=True),
    )
    floor = peak * (10.0 ** (-top_db / 20.0))
    diff_db = 20.0 * (np.log10(np.maximum(tgt_mag, floor)) - np.log10(np.maximum(pred_mag, floor)))
    # _numpy_reflect_stft_mag returns shape (..., n_frames, n_freq).
    per_frame = np.sqrt(np.mean(diff_db * diff_db, axis=-1))
    return float(np.mean(per_frame))


class TestLogSpectralDistance:
    """Tests for short-time log_spectral_distance (L2 LSD in dB, Gray & Markel 1976)."""

    def test_identical_signals_are_exact_zero(self) -> None:
        sig = jnp.sin(jnp.linspace(0.0, 20.0, 1024, dtype=jnp.float32))
        result = log_spectral_distance(sig, sig)
        assert isinstance(result, jax.Array)
        assert result.shape == ()
        assert float(result) == 0.0

    def test_exact_2x_scaling_equals_20_log10_2_db(self) -> None:
        """For wideband signals with no bin at the floor, LSD(2x, x) == 20 log10(2) dB."""
        rng = np.random.default_rng(160)
        sig_np = rng.standard_normal(4096).astype(np.float32)
        sig = jnp.asarray(sig_np, dtype=jnp.float32)
        expected = np.float64(20.0 * np.log10(2.0))

        # Verify no bin hits the default 80 dB floor on this wideband noise fixture.
        mag = _numpy_reflect_stft_mag(sig_np, n_fft=1024, hop_length=256)
        assert float(np.min(mag)) > float(2.0 * np.max(mag) * 10.0 ** (-80.0 / 20.0))

        with jax.enable_x64(True):
            x64 = jnp.asarray(sig_np, dtype=jnp.float64)
            lsd64 = functools.partial(_stft_lsd_float64, n_fft=1024, hop_length=256)
            cond = float(mixed_condition_number(lsd64, 2.0 * x64, x64))

        got = log_spectral_distance(jnp.float32(2.0) * sig, sig)
        assert_forward_error(
            got,
            expected,
            condition=cond,
            what="log_spectral_distance(2x, x) == 20 log10(2) dB",
        )

    def test_symmetric_in_arguments(self) -> None:
        rng = np.random.default_rng(161)
        a = jnp.asarray(rng.standard_normal((2, 2048)).astype(np.float32))
        b = jnp.asarray((0.3 * rng.standard_normal((2, 2048))).astype(np.float32))
        assert float(log_spectral_distance(a, b)) == float(log_spectral_distance(b, a))

    @pytest.mark.parametrize("scale", [1e-25, 1e-6, 1e6, 1e25])
    def test_invariant_under_common_scaling(self, scale: float) -> None:
        rng = np.random.default_rng(162)
        pred_np = rng.standard_normal(2048).astype(np.float32)
        tgt_np = (pred_np + 0.25 * rng.standard_normal(2048)).astype(np.float32)
        expected = np.float64(_numpy_reflect_lsd_float64(pred_np, tgt_np))

        with jax.enable_x64(True):
            p64 = jnp.asarray(pred_np, dtype=jnp.float64)
            t64 = jnp.asarray(tgt_np, dtype=jnp.float64)
            lsd64 = functools.partial(_stft_lsd_float64, n_fft=1024, hop_length=256)
            cond = float(mixed_condition_number(lsd64, p64, t64))

        scale_f32 = jnp.asarray(scale, dtype=jnp.float32)
        got = log_spectral_distance(
            scale_f32 * jnp.asarray(pred_np, dtype=jnp.float32),
            scale_f32 * jnp.asarray(tgt_np, dtype=jnp.float32),
        )
        assert_forward_error(
            got,
            expected,
            condition=cond,
            what=f"log_spectral_distance scale invariance at scale={scale}",
        )

    def test_chirp_vs_time_reversal_matches_float64_reference(self) -> None:
        """A 200..6000 Hz 1 s chirp vs its time reversal scores around 23 dB."""
        rng = np.random.default_rng(163)
        sr = 16000
        t = np.arange(sr, dtype=np.float64) / sr
        # Linear instantaneous frequency from 200 Hz to 6000 Hz over 1 second.
        chirp = np.sin(2.0 * np.pi * (200.0 * t + 0.5 * (6000.0 - 200.0) * t**2))
        noise = 1e-3 * rng.standard_normal(sr)
        sig_np = (chirp + noise).astype(np.float32)
        rev_np = sig_np[::-1].copy()

        expected = _numpy_reflect_lsd_float64(sig_np, rev_np, n_fft=1024, hop_length=256)
        assert 15.0 < expected < 35.0

        with jax.enable_x64(True):
            p64 = jnp.asarray(sig_np, dtype=jnp.float64)
            t64 = jnp.asarray(rev_np, dtype=jnp.float64)
            lsd64 = functools.partial(_stft_lsd_float64, n_fft=1024, hop_length=256)
            cond = float(mixed_condition_number(lsd64, p64, t64))
            got64 = log_spectral_distance(p64, t64)
            assert_forward_error(
                got64,
                np.float64(expected),
                condition=cond,
                what="float64 chirp vs time reversal LSD",
            )

        got32 = log_spectral_distance(jnp.asarray(sig_np), jnp.asarray(rev_np))
        assert_forward_error(
            got32,
            np.float64(expected),
            condition=cond,
            what="float32 chirp vs time reversal LSD",
        )

    def test_two_silent_and_one_silent_signals(self) -> None:
        t = jnp.arange(2048, dtype=jnp.float32) / 16000.0
        tone = jnp.sin(2.0 * jnp.pi * 440.0 * t)
        silence = jnp.zeros_like(tone)

        both_silent = log_spectral_distance(silence, silence)
        assert float(both_silent) == 0.0

        one_silent_a = log_spectral_distance(silence, tone)
        one_silent_b = log_spectral_distance(tone, silence)
        assert bool(jnp.isfinite(one_silent_a))
        assert 0.0 < float(one_silent_a) <= 80.0
        assert float(one_silent_a) == float(one_silent_b)

    def test_jit_vmap_scan_and_strict_promotion(self) -> None:
        rng = np.random.default_rng(164)
        base_np = rng.standard_normal(2048).astype(np.float32)
        perturbed_np = base_np.copy()
        perturbed_np[1280:] += (0.2 * rng.standard_normal(2048 - 1280)).astype(np.float32)
        base = jnp.asarray(base_np, dtype=jnp.float32)
        perturbed = jnp.asarray(perturbed_np, dtype=jnp.float32)

        with jax.enable_x64(True):
            p64 = jnp.asarray(perturbed_np, dtype=jnp.float64)
            t64 = jnp.asarray(base_np, dtype=jnp.float64)
            lsd64 = functools.partial(_stft_lsd_float64, n_fft=256, hop_length=64)
            ref_val = np.float64(lsd64(p64, t64))
            val_cond = float(mixed_condition_number(lsd64, p64, t64))

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
            fn = functools.partial(log_spectral_distance, n_fft=256, hop_length=64)
            eager = fn(perturbed, base)
            jitted = jax.jit(fn)(perturbed, base)
            assert_forward_error(eager, ref_val, condition=val_cond, what="eager LSD")
            assert_forward_error(jitted, ref_val, condition=val_cond, what="jit LSD")

            # Batched vmap matches stacked mean.
            preds_b = jnp.stack([perturbed, base], axis=0)
            targets_b = jnp.stack([base, base], axis=0)
            per_sample = jax.vmap(fn)(preds_b, targets_b)
            assert per_sample.shape == (2,)
            assert float(per_sample[1]) == 0.0
            assert float(fn(preds_b, targets_b)) == pytest.approx(float(jnp.mean(per_sample)))

            # lax.scan over 3 pairs with 2x scaling.
            three_t = jnp.stack([base, base, base], axis=0)
            three_p = jnp.float32(2.0) * three_t

            def _scan_body(
                acc: jax.Array, pair: tuple[jax.Array, jax.Array]
            ) -> tuple[jax.Array, jax.Array]:
                val = fn(pair[0], pair[1])
                return acc + val, val

            scan_total, scan_rows = jax.lax.scan(_scan_body, jnp.float32(0.0), (three_p, three_t))
            assert scan_rows.shape == (3,)
            assert bool(jnp.all(jnp.isfinite(scan_rows)))
            assert float(scan_total) == pytest.approx(
                3.0 * float(fn(jnp.float32(2.0) * base, base))
            )

    def test_grad_matches_float64_and_handles_identical_frames(self) -> None:
        rng = np.random.default_rng(165)
        # First half identical (produces identical STFT frames where sqrt(0) has infinite slope),
        # second half differs so the gradient on the second half is nonzero.
        base_np = rng.standard_normal(2048).astype(np.float32)
        perturbed_np = base_np.copy()
        perturbed_np[1280:] += (0.2 * rng.standard_normal(2048 - 1280)).astype(np.float32)
        base = jnp.asarray(base_np, dtype=jnp.float32)
        perturbed = jnp.asarray(perturbed_np, dtype=jnp.float32)
        silence = jnp.zeros_like(base)

        diff_p_np = rng.standard_normal(1024).astype(np.float32)
        diff_t_np = rng.standard_normal(1024).astype(np.float32)
        with jax.enable_x64(True):
            lsd64 = functools.partial(_stft_lsd_float64, n_fft=256, hop_length=64)
            dp64 = jnp.asarray(diff_p_np, dtype=jnp.float64)
            dt64 = jnp.asarray(diff_t_np, dtype=jnp.float64)
            grad_lsd64 = jax.grad(lsd64, argnums=0)
            ref_grad = np.asarray(grad_lsd64(dp64, dt64), dtype=np.float64)
            grad_cond = float(mixed_condition_number(grad_lsd64, dp64, dt64))

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
            fn = functools.partial(log_spectral_distance, n_fft=256, hop_length=64)

            # Identical signals: exact 0.0 gradient without NaN from sqrt(0).
            grad_same = jax.grad(fn)(base, base)
            assert bool(jnp.all(jnp.isfinite(grad_same)))
            assert float(jnp.max(jnp.abs(grad_same))) == 0.0

            # Both silent: exact 0.0 gradient without NaN.
            grad_silent = jax.grad(fn)(silence, silence)
            assert bool(jnp.all(jnp.isfinite(grad_silent)))
            assert float(jnp.max(jnp.abs(grad_silent))) == 0.0

            # Partially identical frames: finite everywhere and nonzero on the perturbed tail.
            grad_partial = jax.grad(fn)(perturbed, base)
            assert bool(jnp.all(jnp.isfinite(grad_partial)))
            assert bool(jnp.any(grad_partial[1280:] != 0.0))

            # General gradient matches float64 reference within condition-derived bound.
            grad_diff = jax.grad(fn)(
                jnp.asarray(diff_p_np, dtype=jnp.float32),
                jnp.asarray(diff_t_np, dtype=jnp.float32),
            )
            assert_forward_error(
                grad_diff,
                ref_grad,
                condition=grad_cond,
                what="float32 LSD gradient vs float64 reference",
            )

    def test_invalid_parameters_raise(self) -> None:
        sig = jnp.ones(16, dtype=jnp.float32)
        with pytest.raises(ValueError, match="at least n_fft"):
            log_spectral_distance(sig, sig, n_fft=32)
        with pytest.raises(ValueError, match="n_fft"):
            log_spectral_distance(sig, sig, n_fft=1)
        with pytest.raises(ValueError, match="hop_length"):
            log_spectral_distance(sig, sig, n_fft=8, hop_length=16)
        with pytest.raises(ValueError, match="at least 1D"):
            log_spectral_distance(jnp.asarray(1.0), jnp.asarray(1.0), n_fft=2)
        with pytest.raises(TypeError, match="n_fft"):
            log_spectral_distance(sig, sig, n_fft=True)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="top_db"):
            log_spectral_distance(sig, sig, n_fft=8, top_db=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="top_db"):
            log_spectral_distance(sig, sig, n_fft=8, top_db=0.0)
        with pytest.raises(ValueError, match="top_db"):
            log_spectral_distance(sig, sig, n_fft=8, top_db=float("inf"))

    def test_registry_marks_log_spectral_distance_symmetric(self) -> None:
        entry = MetricRegistry().get("log_spectral_distance")
        assert entry.domain == "audio"
        assert entry.properties.is_symmetric is True

    def test_identical_and_half_silent_signals_under_jit_have_exact_zero_gradient(self) -> None:
        """Compiled value_and_grad gives exact 0 on equal copies (including width 128) and matches eager on half-silent."""
        for metric_name, metric in (
            ("log_spectral_distance", log_spectral_distance),
            ("spectral_convergence", spectral_convergence),
        ):
            vg_default = jax.jit(jax.value_and_grad(metric))
            for length in (1024, 4096, 16000):
                sample0 = (
                    np.random.default_rng(16800 + length).standard_normal(length).astype(np.float32)
                )
                vg_w128 = (
                    jax.jit(jax.value_and_grad(metric))
                    .lower(jnp.asarray(sample0), jnp.asarray(sample0.copy()))
                    .compile(compiler_options={"xla_cpu_prefer_vector_width": 128})
                )
                for seed in range(8):
                    arr = (
                        np.random.default_rng(16800 + length + seed)
                        .standard_normal(length)
                        .astype(np.float32)
                    )
                    x = jnp.asarray(arr)
                    x_copy = jnp.asarray(arr.copy())
                    for label, fn in (("default", vg_default), ("width128", vg_w128)):
                        val, grad = fn(x, x_copy)
                        assert float(val) == 0.0, (
                            f"{metric_name} {label} length={length} seed={seed}: val={float(val)}"
                        )
                        assert float(jnp.max(jnp.abs(grad))) == 0.0, (
                            f"{metric_name} {label} length={length} seed={seed}: "
                            f"grad_norm={float(jnp.linalg.norm(grad))}"
                        )

        # Odd and unusual frame/hop sizes stay exact on identical signals and match the float64
        # reference on a single changed sample (the strictest input for the frame-difference mask).
        def _numpy_reflect_sc_float64(
            pred: np.ndarray, tgt: np.ndarray, *, n_fft: int, hop_length: int
        ) -> float:
            pred_mag = _numpy_reflect_stft_mag(pred, n_fft=n_fft, hop_length=hop_length)
            tgt_mag = _numpy_reflect_stft_mag(tgt, n_fft=n_fft, hop_length=hop_length)
            return float(np.linalg.norm(tgt_mag - pred_mag) / np.linalg.norm(tgt_mag))

        rng_odd = np.random.default_rng(16802)
        for n_fft, hop_length in ((255, 64), (7, 3), (512, 100), (256, 256)):
            sizes = {"n_fft": n_fft, "hop_length": hop_length}
            target_np = rng_odd.standard_normal(4 * n_fft + 13).astype(np.float32)
            pred_np = target_np.copy()
            pred_np[target_np.size // 2] += 1.0
            target_j = jnp.asarray(target_np)
            pred_j = jnp.asarray(pred_np)
            for metric_name, metric, metric64, reference in (
                (
                    "log_spectral_distance",
                    log_spectral_distance,
                    _stft_lsd_float64,
                    _numpy_reflect_lsd_float64,
                ),
                (
                    "spectral_convergence",
                    spectral_convergence,
                    _stft_sc_float64,
                    _numpy_reflect_sc_float64,
                ),
            ):
                fn = functools.partial(metric, **sizes)
                v_eq, g_eq = jax.jit(jax.value_and_grad(fn))(
                    target_j, jnp.asarray(target_np.copy())
                )
                assert float(v_eq) == 0.0
                assert float(jnp.max(jnp.abs(g_eq))) == 0.0

                expected = np.float64(reference(pred_np, target_np, **sizes))
                with jax.enable_x64(True):
                    condition = float(
                        mixed_condition_number(
                            functools.partial(metric64, **sizes),
                            jnp.asarray(pred_np, dtype=jnp.float64),
                            jnp.asarray(target_np, dtype=jnp.float64),
                        )
                    )
                got = jax.jit(fn)(pred_j, target_j)
                assert_forward_error(
                    got,
                    expected,
                    condition=max(condition, 1.0),
                    what=f"{metric_name} n_fft={n_fft} hop={hop_length} one changed sample",
                )

        # Half-silent copy at length 4096: identical frames must not add noise to the jit gradient.
        arr4k = np.random.default_rng(16801).standard_normal(4096).astype(np.float32)
        half4k = arr4k.copy()
        half4k[2048:] = 0.0
        p_half = jnp.asarray(half4k)
        t_full = jnp.asarray(arr4k)
        val_eager, grad_eager = jax.value_and_grad(log_spectral_distance)(p_half, t_full)
        val_jit, grad_jit = jax.jit(jax.value_and_grad(log_spectral_distance))(p_half, t_full)
        assert float(val_jit) == pytest.approx(float(val_eager), rel=1e-6, abs=1e-6)
        assert_forward_error(
            grad_jit,
            np.asarray(grad_eager, dtype=np.float64),
            condition=1.0,
            what="half-silent length=4096 jit vs eager gradient",
        )

    def test_power_of_two_and_5e37_scale_invariance_value_and_gradient(self) -> None:
        """Power-of-two rescaling is bit-exact for value and normal gradients; 5e37 matches f64."""
        rng = np.random.default_rng(166)
        tiny32 = float(jnp.finfo(jnp.float32).tiny)

        for length, n_fft in ((16, 16), (1024, 1024), (1024, 256)):
            tgt_unit = jnp.asarray(rng.standard_normal(length).astype(np.float32))
            pred_unit = tgt_unit + jnp.float32(0.1) * jnp.asarray(
                rng.standard_normal(length).astype(np.float32)
            )
            for name, fn in (
                (
                    "log_spectral_distance",
                    functools.partial(log_spectral_distance, n_fft=n_fft, hop_length=n_fft // 4),
                ),
                (
                    "spectral_convergence",
                    functools.partial(spectral_convergence, n_fft=n_fft, hop_length=n_fft // 4),
                ),
            ):
                val_unit, grad_unit = jax.value_and_grad(fn)(pred_unit, tgt_unit)
                grad_unit_np = np.asarray(grad_unit)
                for scale in (2.0**-60, 2.0**60, 2.0**110, 2.0**124):
                    scale32 = jnp.float32(scale)
                    val_s, grad_s = jax.value_and_grad(fn)(pred_unit * scale32, tgt_unit * scale32)
                    assert float(val_s) == float(val_unit), (
                        f"{name} len={length} n_fft={n_fft} scale={scale:g}: "
                        f"{float(val_s)} != {float(val_unit)}"
                    )
                    assert bool(jnp.all(jnp.isfinite(grad_s))), f"{name} non-finite grad {scale:g}"
                    normal = np.abs(grad_unit_np) > 4.0 * tiny32 * scale
                    if np.any(normal):
                        assert np.array_equal(
                            np.asarray(grad_s * scale32)[normal], grad_unit_np[normal]
                        ), f"{name} len={length} n_fft={n_fft} scale={scale:g} grad not bit-exact"

        # Non-power-of-two 5e37 case gated by condition-number bound against float64.
        tgt_np = rng.standard_normal(1024).astype(np.float32)
        pred_np = (tgt_np + 0.1 * rng.standard_normal(1024)).astype(np.float32)
        scale5 = jnp.float32(5e37)
        p5 = jnp.asarray(pred_np) * scale5
        t5 = jnp.asarray(tgt_np) * scale5
        lsd_256 = functools.partial(log_spectral_distance, n_fft=256, hop_length=64)
        sc_256 = functools.partial(spectral_convergence, n_fft=256, hop_length=64)
        with jax.enable_x64(True):
            p64 = jnp.asarray(np.asarray(p5), dtype=jnp.float64)
            t64 = jnp.asarray(np.asarray(t5), dtype=jnp.float64)
            lsd64_fn = functools.partial(_stft_lsd_float64, n_fft=256, hop_length=64)
            ref_lsd = float(lsd64_fn(p64, t64))
            cond_lsd = float(mixed_condition_number(lsd64_fn, p64, t64))
            ref_sc = float(sc_256(p64, t64))
            cond_sc = float(mixed_condition_number(sc_256, p64, t64))
        val_lsd, grad_lsd = jax.value_and_grad(lsd_256)(p5, t5)
        val_sc, grad_sc = jax.value_and_grad(sc_256)(p5, t5)
        assert bool(jnp.all(jnp.isfinite(grad_lsd)))
        assert bool(jnp.all(jnp.isfinite(grad_sc)))
        assert_forward_error(
            val_lsd, np.float64(ref_lsd), condition=max(cond_lsd, 1.0), what="lsd 5e37"
        )
        assert_forward_error(
            val_sc, np.float64(ref_sc), condition=max(cond_sc, 1.0), what="sc 5e37"
        )

    def test_top_db_limit_enforced_per_dtype_eager_and_jit(self) -> None:
        """top_db is refused when 10^(-top_db/20) falls below finfo(dtype).tiny."""
        rng = np.random.default_rng(167)
        sig_np = rng.standard_normal(512).astype(np.float32)
        half_silent_np = sig_np.copy()
        half_silent_np[:256] = 0.0

        # float32: -20 * log10(finfo(float32).tiny) ~= 758.59 dB.
        p32 = jnp.asarray(half_silent_np, dtype=jnp.float32)
        t32 = jnp.asarray(sig_np, dtype=jnp.float32)
        val_ok_32 = log_spectral_distance(p32, t32, n_fft=128, hop_length=32, top_db=758.0)
        assert bool(jnp.isfinite(val_ok_32))
        val_ok_32_jit = jax.jit(
            lambda a, b: log_spectral_distance(a, b, n_fft=128, hop_length=32, top_db=758.0)
        )(p32, t32)
        assert bool(jnp.isfinite(val_ok_32_jit))
        with pytest.raises(ValueError, match=r"758\."):
            log_spectral_distance(p32, t32, n_fft=128, hop_length=32, top_db=759.0)
        with pytest.raises(ValueError, match=r"758\."):
            jax.jit(
                lambda a, b: log_spectral_distance(a, b, n_fft=128, hop_length=32, top_db=759.0)
            )(p32, t32)

        # float64: -20 * log10(finfo(float64).tiny) ~= 6153.05 dB.
        with jax.enable_x64(True):
            p64 = jnp.asarray(half_silent_np, dtype=jnp.float64)
            t64 = jnp.asarray(sig_np, dtype=jnp.float64)
            val_ok_64 = log_spectral_distance(p64, t64, n_fft=128, hop_length=32, top_db=6153.0)
            assert bool(jnp.isfinite(val_ok_64))
            val_ok_64_jit = jax.jit(
                lambda a, b: log_spectral_distance(a, b, n_fft=128, hop_length=32, top_db=6153.0)
            )(p64, t64)
            assert bool(jnp.isfinite(val_ok_64_jit))
            with pytest.raises(ValueError, match=r"6153\."):
                log_spectral_distance(p64, t64, n_fft=128, hop_length=32, top_db=6154.0)
            with pytest.raises(ValueError, match=r"6153\."):
                jax.jit(
                    lambda a, b: log_spectral_distance(
                        a, b, n_fft=128, hop_length=32, top_db=6154.0
                    )
                )(p64, t64)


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
            "log_spectral_distance",
            "mel_cepstral_distortion",
            "signal_to_noise_ratio",
        ]
        for name in expected:
            assert registry.has(name), f"Metric '{name}' not registered"

    def test_audio_domain(self) -> None:
        registry = MetricRegistry()
        audio_metrics = registry.list_by_domain("audio")
        assert len(audio_metrics) == 4
