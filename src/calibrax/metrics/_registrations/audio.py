"""Registrations of the built-in ``audio`` metrics."""

from __future__ import annotations

from calibrax.core.models import MetricDirection
from calibrax.metrics._registry import MetricRegistry
from calibrax.metrics._types import (
    MetricEntry,
    MetricFn,
    MetricProperties,
    MetricSignature,
    MetricTier,
)
from calibrax.metrics.functional.audio import (
    log_spectral_distance,
    mel_cepstral_distortion,
    signal_to_noise_ratio,
    spectral_convergence,
)


def register() -> None:
    """Register 4 audio metrics at import time."""
    registry = MetricRegistry()
    builtins: list[tuple[str, MetricFn, str, MetricDirection, bool, tuple[str, ...]]] = [
        (
            "spectral_convergence",
            spectral_convergence,
            "STFT-magnitude spectral convergence ratio",
            MetricDirection.LOWER,
            False,
            ("scale",),
        ),
        (
            "log_spectral_distance",
            log_spectral_distance,
            "Short-time L2 log-spectral distance (dB)",
            MetricDirection.LOWER,
            True,
            ("scale",),
        ),
        (
            "mel_cepstral_distortion",
            mel_cepstral_distortion,
            "Mel cepstral distortion (dB)",
            MetricDirection.LOWER,
            True,
            (),
        ),
        (
            "signal_to_noise_ratio",
            signal_to_noise_ratio,
            "Signal-to-noise ratio (dB)",
            MetricDirection.HIGHER,
            True,
            ("scale",),
        ),
    ]
    for name, fn, desc, direction, is_symmetric, invariances in builtins:
        entry = MetricEntry(
            name=name,
            fn=fn,
            tier=MetricTier.PURE_FUNCTION,
            domain="audio",
            direction=direction,
            description=desc,
            signature=MetricSignature.PREDICTIONS_TARGETS,
            properties=MetricProperties(is_symmetric=is_symmetric, invariances=invariances),
        )
        registry.register(name, entry)
