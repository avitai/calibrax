"""Seismic misfits for full-waveform inversion (FWI): data and model misfits on traces and models.

Pure functions on seismic gathers and velocity models, each a scalar that ``jax.grad`` and
``jax.jit`` go through, so an inversion loop can descend on it. Gathers are shaped
``(..., n_time)``: the last axis is time and every leading axis an independent trace (a receiver,
a shot). Velocity models are ``(H, W)`` images, or ``(H, W, C)``.

Registered with ``domain="seismic"``.

Includes 10 functions: seismic_l2_misfit, seismic_l2_misfit_normalized,
seismic_relative_model_misfit, seismic_cross_correlation_misfit,
seismic_velocity_ssim_misfit, seismic_wasserstein2_misfit, seismic_soft_dtw_misfit,
seismic_envelope_misfit, seismic_awi_misfit, seismic_unbalanced_ot_misfit.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.custom_derivatives import SymbolicZero
from jax.typing import ArrayLike
from substrax.math import frexp, pow2_divisor, safe_sqrt, scaled_norm, working_float_dtype
from substrax.solver import nan_when_false
from substrax.validation import validate_positive_int

from calibrax.metrics._utils import (
    _per_sample_pow2_divisor,
    _prepare_arrays,
    _scaled_centered,
    relative_l2_norm_ratio,
    safe_norm,
)
from calibrax.metrics.functional._unbalanced_sinkhorn import (
    _unbalanced_sinkhorn_cost_divergence,
)
from calibrax.metrics.functional.image import ssim
from calibrax.metrics.functional.regression import relative_error


def _inexact_pair(predictions: ArrayLike, targets: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """Prepare matched-shape arrays preserving float64 when provided."""
    p_arr = jnp.asarray(predictions)
    t_arr = jnp.asarray(targets)
    work_dtype = working_float_dtype(p_arr, t_arr)
    return _prepare_arrays(p_arr, t_arr, dtype=work_dtype)


def _validate_time_axis(pred: jax.Array) -> None:
    """Ensure seismic gathers have at least one trailing time sample."""
    if pred.ndim < 1 or pred.shape[-1] < 1:
        msg = f"Seismic gathers require at least 1 time sample, got shape {pred.shape}"
        raise ValueError(msg)


def _inexact_traces(predictions: ArrayLike, targets: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """Prepare ``(n_traces, n_time)`` gathers preserving float64 when provided."""
    pred, target = _inexact_pair(predictions, targets)
    _validate_time_axis(pred)
    return pred.reshape(-1, pred.shape[-1]), target.reshape(-1, target.shape[-1])


def seismic_l2_misfit(predictions: ArrayLike, targets: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """L2 data misfit: the mean squared difference of predicted and observed gathers.

    The least-squares data term of FWI, ``mean((predictions - targets)**2)``.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        Symmetric. Differentiable everywhere.

    Args:
        predictions: Predicted (modelled) data, shape ``(..., n_time)``.
        targets: Observed data, the same shape.

    Returns:
        The mean squared difference, a scalar. 0.0 for identical inputs.

    Raises:
        ValueError: If the shapes differ.

    Examples:
        >>> import jax.numpy as jnp
        >>> d = jnp.sin(jnp.linspace(0, 10, 256))
        >>> float(seismic_l2_misfit(d, d))
        0.0
    """
    pred, target = _inexact_pair(predictions, targets)
    return jnp.mean(jnp.square(pred - target))


def seismic_l2_misfit_normalized(predictions: ArrayLike, targets: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Normalized L2 data misfit: ``mean((p - t)^2) / mean(t^2)``.

    :func:`seismic_l2_misfit` over the observed data's energy, so misfits compare across shots of
    different amplitude. Computed via :func:`calibrax.metrics._utils.relative_l2_norm_ratio`
    squared (built on :func:`substrax.math.scaled_norm_ratio`), so the ratio is invariant to
    amplitude scale and returns ``NaN`` with exact zero gradient when ``targets`` is all zeros.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf). Returns ``NaN`` when ``targets`` has zero norm.
        Not symmetric (normalized by the targets' energy).

    Args:
        predictions: Predicted (modelled) data, shape ``(..., n_time)``.
        targets: Observed data, the same shape.

    Returns:
        The normalized mean squared difference, a scalar. 0.0 for identical non-zero inputs;
        ``NaN`` when ``targets`` is all zeros.

    Raises:
        ValueError: If the shapes differ.

    Examples:
        >>> import jax.numpy as jnp
        >>> d = jnp.sin(jnp.linspace(0, 10, 256))
        >>> float(seismic_l2_misfit_normalized(d, d))
        0.0
    """
    pred, target = _inexact_pair(predictions, targets)
    return jnp.square(relative_l2_norm_ratio(pred, target))


def seismic_relative_model_misfit(predictions: ArrayLike, targets: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Relative model misfit: ``||m_pred - m_true||_2 / ||m_true||_2``.

    The velocity-model error an inversion result is scored by against the true model: one ratio of
    norms over the whole model, delegating to
    :func:`calibrax.metrics.functional.regression.relative_error`. Returns ``NaN`` with exact
    zero gradient when ``targets`` is all zeros.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf). Returns ``NaN`` when ``targets`` has zero norm.
        Not symmetric (normalized by the true model's norm), and not a true metric (the
        normalization breaks the triangle inequality).

    Args:
        predictions: Predicted model, any shape.
        targets: True model, the same shape.

    Returns:
        The relative L2 model error, a scalar. 0.0 for identical non-zero inputs; ``NaN`` when
        ``targets`` is all zeros.

    Raises:
        ValueError: If the shapes differ.

    Examples:
        >>> import jax.numpy as jnp
        >>> m = jnp.linspace(1500.0, 6000.0, 256)
        >>> float(seismic_relative_model_misfit(m, m))
        0.0
    """
    return relative_error(predictions, targets)


def _ncc_misfit_trace(target: jax.Array, prediction: jax.Array) -> jax.Array:
    """``1 - max`` normalized (demeaned) cross-correlation over every linear lag, for one trace.

    Args:
        target: An observed trace.
        prediction: A predicted trace of the same length.

    Returns:
        The trace's misfit, in [0, 2].
    """
    dtype = target.dtype
    zero = dtype.type(0.0)
    one = dtype.type(1.0)
    tc, _, _, t_const = _scaled_centered(target)
    pc, _, _, p_const = _scaled_centered(prediction)
    denom = safe_norm(tc) * safe_norm(pc)
    flat = t_const.reshape(()) | p_const.reshape(()) | (denom == zero)
    safe_denom = jnp.where(flat, one, denom)
    corr = jnp.correlate(tc, pc, mode="full", precision=lax.Precision.HIGHEST) / safe_denom
    # A normalized cross-correlation lies in [-1, 1]; the clip removes rounding past the bounds.
    misfit = one - jnp.clip(jnp.max(corr), -one, one)
    # Two identical traces correlate exactly 1 at lag 0, the maximum, so the misfit and its
    # gradient are exactly 0 there; the rounded quotient reads 1 - ulp on some traces. A flat
    # trace has no correlation structure, so against any other trace it scores the worst, 1.
    misfit = jnp.where(flat, one, misfit)
    return jnp.where(jnp.all(target == prediction), zero, misfit)


@jax.jit(inline=True)
def _ncc_misfit_core(pred_raw: jax.Array, target_raw: jax.Array) -> jax.Array:
    """Compiled trace-averaged normalized cross-correlation misfit."""
    work_dtype = working_float_dtype(pred_raw.dtype, target_raw.dtype)
    pred = pred_raw if pred_raw.dtype == work_dtype else pred_raw.astype(work_dtype)
    target = target_raw if target_raw.dtype == work_dtype else target_raw.astype(work_dtype)
    n_time = pred.shape[-1]
    return jnp.mean(
        jax.vmap(_ncc_misfit_trace)(target.reshape(-1, n_time), pred.reshape(-1, n_time))
    )


def seismic_cross_correlation_misfit(predictions: ArrayLike, targets: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_arrays
    """Normalized cross-correlation misfit: ``1 - max`` NCC for each trace, then the mean.

    Each trace is demeaned, its linear cross-correlation with the predicted trace is divided by
    the two norms, and the maximum over every lag is taken. A pure time shift moves the
    correlation peak to the shift's lag, so the misfit stays near 0 where the L2 misfit grows.

    The correlation is linear, not circular: a shifted trace loses the samples that leave the
    window, so for a shift of ``s`` samples the maximum NCC is slightly below 1. Zero-pad the
    traces for an exactly shift-invariant score.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, 2].
        Symmetric. Differentiable: the maximum over lags is piecewise smooth, attained at one lag
        almost surely.

    Args:
        predictions: Predicted traces, shape ``(..., n_time)``.
        targets: Observed traces, the same shape.

    Returns:
        The mean ``1 - max NCC`` over traces, a scalar. 0.0 for identical inputs.

    Raises:
        ValueError: If the shapes differ.

    Examples:
        >>> import jax.numpy as jnp
        >>> d = jnp.sin(jnp.linspace(0, 10, 256))
        >>> float(seismic_cross_correlation_misfit(d, d))
        0.0
    """
    pred, target = _prepare_arrays(predictions, targets)
    _validate_time_axis(pred)
    return _ncc_misfit_core(pred, target)


def seismic_velocity_ssim_misfit(
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    max_val: float | jax.Array | None = None,
) -> jax.Array:
    """SSIM misfit on velocity models: ``1 - SSIM``, with the image SSIM.

    :func:`calibrax.metrics.functional.image.ssim` (Wang et al. 2004, Gaussian window). A velocity
    model's values are physical (m/s), so ``max_val``, the dynamic range in SSIM's stability
    constants, defaults to the targets' range rather than the image default of 1.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, 2] (SSIM in [-1, 1]; [0, 1] in practice).
        Symmetric only for a given ``max_val``: the default reads the targets' range, so
        swapping models whose ranges differ changes the value. Differentiable, as the
        image SSIM is.

    Args:
        predictions: Predicted velocity model, shape ``(H, W)`` or ``(H, W, C)``.
        targets: True velocity model, the same shape.
        max_val: The dynamic range; ``max(targets) - min(targets)`` by default
            (falling back to the scaled unit range ``1.0`` when ``targets`` is
            constant, so constant-target misfit against a varying prediction is
            scale-invariant rather than clamping ``max_val`` at ``_EPSILON``).

    Returns:
        ``1 - SSIM``, a scalar. 0.0 for identical models.

    Examples:
        >>> import jax.numpy as jnp
        >>> m = jnp.linspace(1500.0, 6000.0, 48 * 48).reshape(48, 48)
        >>> float(seismic_velocity_ssim_misfit(m, m))
        0.0
    """
    pred, target = _inexact_pair(predictions, targets)
    if max_val is None:
        dtype = target.dtype
        one = dtype.type(1.0)
        scale = pow2_divisor(jnp.maximum(jnp.max(jnp.abs(pred)), jnp.max(jnp.abs(target))))
        inv_scale = one / scale
        pred_s = pred * inv_scale
        target_s = target * inv_scale
        hi = jnp.max(target_s)
        lo = jnp.min(target_s)
        is_const = (hi - lo) == dtype.type(0.0)
        max_val_s = jnp.where(is_const, one, hi - lo)
        return one - ssim(pred_s, target_s, max_val=max_val_s)
    return 1.0 - ssim(pred, target, max_val=max_val)


#: The normalizations ``seismic_wasserstein2_misfit`` turns a signed trace into a density with.
_W2_NORMALIZATIONS = ("linear", "softplus")


def _softplus_difference(a: jax.Array, b: jax.Array) -> jax.Array:
    """``softplus(a) - softplus(b)``, computed from ``a - b`` rather than as a difference.

    ``(1 + e^a) / (1 + e^b) = 1 + sigmoid(b) expm1(a - b)``, so the difference is
    ``log1p(sigmoid(b) expm1(a - b))``: no cancellation when ``a`` and ``b`` are close. The branch
    taken keeps the ``expm1`` argument non-positive, so it never overflows, and the argument is
    clamped inside each branch so the one not taken has a finite gradient too.

    Args:
        a: First argument.
        b: Second argument, the same shape.

    Returns:
        ``softplus(a) - softplus(b)``, elementwise.
    """
    delta = a - b
    below = jnp.log1p(jax.nn.sigmoid(b) * jnp.expm1(jnp.minimum(delta, 0.0)))
    above = -jnp.log1p(jax.nn.sigmoid(a) * jnp.expm1(jnp.minimum(-delta, 0.0)))
    return jnp.where(delta <= 0.0, below, above)


def _w2_cell_masses(
    pred: jax.Array,
    target: jax.Array,
    scale: float | None,
    c: float | jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Each trace's cell masses under Engquist & Yang's eq. 4.1, and their difference.

    ``(sigma(f) + c) / S`` with ``sigma`` the identity or ``softplus(scale .)``. The difference
    ``q - p`` is carried from ``sigma(t) - sigma(y)``, not taken between two masses: under the
    linear scaling ``c`` dominates every sample, both densities sit near uniform, and subtracting
    them would leave only rounding.

    Args:
        pred: Predicted traces, ``(n_traces, n_time)``.
        target: Observed traces, the same shape.
        scale: The softplus scale ``b``, or None for the linear scaling.
        c: The buffer, at least 0.

    Returns:
        The predicted masses ``p``, the observed masses ``q``, ``q - p``, and for each trace
        whether both are densities (non-negative with a positive total).
    """
    if scale is None:
        h_pred, h_target = pred + c, target + c
        rise = target - pred
    else:
        h_pred = jax.nn.softplus(scale * pred) + c
        h_target = jax.nn.softplus(scale * target) + c
        rise = _softplus_difference(scale * target, scale * pred)
    total_pred = jnp.sum(h_pred, axis=-1, keepdims=True)
    total_target = jnp.sum(h_target, axis=-1, keepdims=True)
    valid = (
        jnp.all(h_pred >= 0.0, axis=-1)
        & jnp.all(h_target >= 0.0, axis=-1)
        & (total_pred[:, 0] > 0.0)
        & (total_target[:, 0] > 0.0)
    )
    # A trace outside the domain divides by a stand-in (inner where); its misfit is NaN below.
    safe_pred = jnp.where(total_pred > 0.0, total_pred, 1.0)
    safe_target = jnp.where(total_target > 0.0, total_target, 1.0)
    p, q = h_pred / safe_pred, h_target / safe_target
    # q - p = (h_t - h_p) / S_t + p (S_p - S_t) / S_t, with S_p - S_t = -sum(h_t - h_p).
    gap = (rise - p * jnp.sum(rise, axis=-1, keepdims=True)) / safe_target
    return p, q, gap, valid


def _unit_ratio(num: jax.Array, den: jax.Array) -> jax.Array:
    """Compute ``num / den`` returning exact ``1.0`` at ``num == den`` with identical AD.

    On CUDA, XLA single-precision division is not correctly rounded (measured on RTX 4090 under
    JAX 0.12.1: 163,982 of 1,000,000 uniform ``x / x`` evaluations differ from ``1.0``), leaving
    a 1-ULP quantile gap on zero-width tie intervals whose reverse-mode derivative wrt interval
    width leaks a ``~3.8e-17`` gradient residue at identical inputs. Rewriting the ``num == den``
    case as ``1 + (num - den) / den`` yields exact ``1.0`` on every backend while preserving the
    exact derivative ``(den dnum - num dden) / den^2`` to all orders.
    """
    one = jnp.ones((), dtype=num.dtype)
    return jnp.where(num == den, one + (num - den) / den, num / den)


def _wasserstein2_squared_trace(p: jax.Array, q: jax.Array, gap: jax.Array, dt: float) -> jax.Array:
    """``int_0^1 (F^-1 - G^-1)^2 dz`` for one trace's cell masses, exactly.

    Each sample is the mass of its cell ``[i dt, (i + 1) dt]``, so the CDFs ``F`` and ``G`` are
    piecewise linear and so are their inverses: the inverse CDF interpolated linearly between
    samples (Yang et al., Geophysics 2018, p. R49). Between consecutive knots of the two CDFs
    merged (the structure of POT's ``ot.lp.wasserstein_1d``), both quantile functions are linear,
    so the squared gap is a quadratic and ``dz (d0^2 + d0 d1 + d1^2) / 3`` integrates it exactly.

    Each interval's two segments are the ones after the last knot of each CDF in the merged
    order; a zero-mass cell, a jump of the inverse, only ever bounds an interval of zero width.
    A quantile ``e_k + (z - F_k) dt / p_k`` needs ``z - F_k``, which
    as a difference of two CDF values near 1 over a mass near ``1 / n`` would lose all float32
    digits; it is instead a difference of one CDF over the few cells between the two segments,
    plus the carried CDF gap ``D_k = G_k - F_k``.

    Args:
        p: Predicted cell masses, summing to 1.
        q: Observed cell masses, summing to 1.
        gap: ``q - p``, computed without cancellation.
        dt: The sample spacing.

    Returns:
        ``W2^2`` in the units of ``dt`` squared.
    """
    n = p.shape[0]
    zero = jnp.zeros((1,), dtype=p.dtype)
    cdf_p = jnp.concatenate([zero, jnp.cumsum(p)])
    cdf_q = jnp.concatenate([zero, jnp.cumsum(q)])
    cdf_gap = jnp.concatenate([zero, jnp.cumsum(gap)])  # G_k - F_k
    knots = jnp.concatenate([cdf_p, cdf_q])
    from_p = jnp.arange(2 * (n + 1)) < n + 1
    index = jnp.concatenate([jnp.arange(n + 1), jnp.arange(n + 1)])
    order = jnp.argsort(knots, stable=True)
    from_p, index = from_p[order], index[order]
    # The interval after merged knot j lies in the segment of F after the last F knot so far,
    # and likewise for G: a running count, read off the order without comparing floats.
    k = jnp.clip(jnp.cumsum(from_p)[:-1] - 1, 0, n - 1)
    m = jnp.clip(jnp.cumsum(~from_p)[:-1] - 1, 0, n - 1)

    def offsets(i: jax.Array, own: jax.Array) -> tuple[jax.Array, jax.Array]:
        """``z - F_k`` and ``z - G_m`` at the knots ``i``, ``own`` marking knots of ``F``."""
        to_p = jnp.where(own, cdf_p[i] - cdf_p[k], (cdf_q[i] - cdf_q[k]) + cdf_gap[k])
        to_q = jnp.where(own, (cdf_p[i] - cdf_p[m]) - cdf_gap[m], cdf_q[i] - cdf_q[m])
        return to_p, to_q

    lo_p, lo_q = offsets(index[:-1], from_p[:-1])
    hi_p, hi_q = offsets(index[1:], from_p[1:])
    # Each segment's mass is its CDF's own step, so a whole step over its mass is exactly 1 and
    # equal CDFs give an exactly-zero gap, value and gradient. A zero-mass segment bounds only
    # zero-width intervals; the stand-in keeps them finite.
    step_p = cdf_p[k + 1] - cdf_p[k]
    step_q = cdf_q[m + 1] - cdf_q[m]
    mass_p = jnp.where(step_p > 0.0, step_p, 1.0)
    mass_q = jnp.where(step_q > 0.0, step_q, 1.0)
    cells = (k - m).astype(p.dtype)
    d0 = (cells + _unit_ratio(lo_p, mass_p) - _unit_ratio(lo_q, mass_q)) * dt
    d1 = (cells + _unit_ratio(hi_p, mass_p) - _unit_ratio(hi_q, mass_q)) * dt
    return jnp.sum((hi_p - lo_p) * (d0 * d0 + d0 * d1 + d1 * d1)) / 3.0


def seismic_wasserstein2_misfit(
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    normalization: str = "linear",
    b: float | None = None,
    c: float | None = None,
    dt: float = 1.0,
) -> jax.Array:
    """Squared quadratic Wasserstein misfit for each trace, then the mean over traces.

    For each trace, the 1-D ``W2^2(f, g) = int_0^1 |F^-1(z) - G^-1(z)|^2 dz`` (Engquist, Froese
    & Yang, Commun. Math. Sci. 2016, eq. 13; Yang et al., Geophysics 2018, eqs. 9 and 28-29)
    between the predicted and observed traces turned into densities. A pure time shift by ``s``
    scores ``s^2``, so unlike L2 the misfit keeps growing once two wavelets no longer overlap:
    the cycle-skipping defense W2 is used for in full-waveform inversion.

    **Discretization.** Each sample is the mass of its cell, so the CDFs are piecewise linear and
    their inverses interpolate linearly between samples (Yang et al. 2018, p. R49); the integral
    of the squared quantile gap is then exact. It converges at second order in ``dt``, sub-sample
    shifts included, where W2 between the samples as point masses does not converge below one
    sample. The gradient is JAX's own derivative of that exact integral (no custom rule), so
    ``jax.grad``, ``jax.jvp``, ``jax.jacfwd``, ``jax.vmap`` and ``jax.jit`` all apply; in the
    continuum the first variation of ``W2^2`` is the Kantorovich potential (Santambrogio 2015,
    Prop. 7.17).

    **Normalization** (Engquist & Yang, Commun. Pure Appl. Math. 2022, eq. 4.1):
    ``(sigma(f) + c) / S``, with ``S`` each trace's total.

    - ``"linear"`` (default): ``sigma(f) = f``, eq. 1.2. ``c`` defaults to one constant, the l1
      norm of all the targets, as the authors set it for their Marmousi inversions, and is held
      fixed (no gradient), as "fixed in inversion" requires (Yang et al. 2018, p. R48). It keeps
      polarity, since the scaling is one-to-one, but is not strictly convex in a shift (Yang et
      al. 2018, Fig. 3a). A prediction below ``-c`` has no density and scores NaN, as do all-zero
      targets, which leave ``c = 0``.
    - ``"softplus"``: ``sigma(f) = log(1 + e^(b f))``, eq. 1.4, convex in a shift for a proper
      ``b`` (Corollary 4.4); the authors choose ``b`` with ``0.2 <= ||b f||_inf <= 6``. ``b`` has no
      default. ``c`` defaults to 0, since softplus is already positive. It suppresses the negative
      half of a trace; the authors note that adding the same misfit on ``-f`` avoids that bias.

    Squared, magnitude-only densities (``|f|``, ``f^2``, envelopes) are not offered: the same
    authors reject them for FWI as not one-to-one (Yang et al. 2018, p. R48; Engquist & Yang 2022,
    Section 4). The *squared* W2 is returned, smooth at a perfect match. The mean over traces is
    calibrax's reduction; Yang et al. 2018 eq. 28 sums.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf), in units of ``dt`` squared.
        Not symmetric under the linear default, whose ``c`` comes from the targets alone.
        Differentiable. Each trace sorts ``2 n_time + 2`` CDF knots.

    Args:
        predictions: Predicted traces, shape ``(..., n_time)``.
        targets: Observed traces, the same shape.
        normalization: ``"linear"`` or ``"softplus"``. Static under ``jax.jit``.
        b: The softplus scale, positive; required for ``"softplus"``, refused otherwise.
        c: The buffer, at least 0. None means the l1 norm of the targets for ``"linear"`` and 0
            for ``"softplus"``.
        dt: The sample spacing, positive; the misfit is in its units squared.

    Returns:
        The mean ``W2^2`` over traces, a scalar. 0.0 for identical inputs.

    Raises:
        ValueError: If the shapes differ, ``normalization`` is unknown, ``b`` is missing, not
            positive or given for ``"linear"``, ``c`` is negative, or ``dt`` is not positive.

    Examples:
        >>> import jax.numpy as jnp
        >>> d = jnp.sin(jnp.linspace(0, 10, 256))
        >>> float(seismic_wasserstein2_misfit(d, d))
        0.0
    """
    if normalization not in _W2_NORMALIZATIONS:
        msg = f"normalization must be one of {_W2_NORMALIZATIONS}, got {normalization!r}"
        raise ValueError(msg)
    if normalization == "softplus" and (b is None or not b > 0):
        msg = f"the softplus normalization needs a positive scale b, got {b!r}"
        raise ValueError(msg)
    if normalization == "linear" and b is not None:
        msg = f"b scales the softplus normalization only; the linear one takes c, got b={b!r}"
        raise ValueError(msg)
    if c is not None and not c >= 0:
        msg = f"the buffer c must be at least 0, got {c!r}"
        raise ValueError(msg)
    if not dt > 0:
        msg = f"the sample spacing dt must be positive, got {dt!r}"
        raise ValueError(msg)
    pred, target = _inexact_traces(predictions, targets)
    if c is None:
        buffer = lax.stop_gradient(jnp.sum(jnp.abs(target))) if normalization == "linear" else 0.0
    else:
        buffer = c
    scale = b if normalization == "softplus" else None
    p, q, gap, valid = _w2_cell_masses(pred, target, scale, buffer)
    per_trace = jax.vmap(_wasserstein2_squared_trace, in_axes=(0, 0, 0, None))(p, q, gap, dt)
    return jnp.mean(nan_when_false(valid, per_trace))


def _soft_dtw(x: jax.Array, y: jax.Array, gamma: float) -> jax.Array:
    """Soft-DTW of two traces (Cuturi & Blondel, ICML 2017), sweeping anti-diagonals.

    Cell ``R[i, j]`` depends on ``R[i-1, j]``, ``R[i, j-1]`` and ``R[i-1, j-1]``, all on the two
    previous anti-diagonals, so one diagonal is computed at once: ``n + m - 1`` vectorized steps
    carrying two diagonals, where a cell-by-cell recursion takes ``n m`` steps and reverse mode
    stores the whole table at each. This is the schedule GPU implementations use (Maghoumi et
    al., "DeepNAG", 2021). Diagonal ``k`` holds ``R[i, k - i]`` for ``i`` in ``0..n``.

    Args:
        x: A trace, length ``n``.
        y: A trace, length ``m``.
        gamma: The softmin temperature, positive.

    Returns:
        ``R[n, m]``, the soft-DTW cost.
    """
    n, m = x.shape[0], y.shape[0]
    cost = jnp.square(x[:, None] - y[None, :])
    rows = jnp.arange(n + 1)
    inf = jnp.asarray(jnp.inf, dtype=cost.dtype)
    first = jnp.where(rows == 0, 0.0, inf)  # R[0, 0] = 0 anchors the recursion
    second = jnp.full((n + 1,), inf)
    pad = jnp.full((1,), inf)

    def diagonal(
        carry: tuple[jax.Array, jax.Array], k: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        before, last = carry
        cols = k - rows
        inside = (rows >= 1) & (cols >= 1) & (cols <= m)
        up = jnp.concatenate([pad, last[:-1]])  # R[i-1, j]
        across = jnp.concatenate([pad, before[:-1]])  # R[i-1, j-1]
        # A cell outside the table reads a finite stand-in, so its softmin's gradient is finite.
        neighbours = jnp.where(inside, jnp.stack([up, last, across]), 0.0)
        softmin = -gamma * jax.scipy.special.logsumexp(-neighbours / gamma, axis=0)
        step = cost[jnp.clip(rows - 1, 0, n - 1), jnp.clip(cols - 1, 0, m - 1)]
        return (last, jnp.where(inside, step + softmin, inf)), None

    (_, final), _ = lax.scan(diagonal, (first, second), jnp.arange(2, n + m + 1))
    return final[n]


def seismic_soft_dtw_misfit(  # noqa: DOC502  # the shape refusal is raised by _prepare_arrays
    predictions: ArrayLike, targets: ArrayLike, *, gamma: float = 0.01
) -> jax.Array:
    """Soft-DTW divergence for each trace, then the mean: dynamic time warping, differentiable.

    The hard ``min`` of DTW's Bellman recursion becomes a soft minimum at temperature ``gamma``
    (Cuturi & Blondel, ICML 2017), so the alignment is differentiable throughout. A stretched or
    shifted trace aligns along a warping path off the diagonal and costs little where the L2
    misfit is large.

    The soft minimum sits below the hard one, so raw soft-DTW carries a ``gamma``-dependent bias
    along the path. This returns the soft-DTW divergence ``SDTW(p, t) - (SDTW(p, p) + SDTW(t,
    t)) / 2`` (Blondel, Mensch & Vert, AISTATS 2021), non-negative and exactly 0 for identical
    inputs; a final clip at 0 removes rounding below it.

    On misaligned traces the divergence's residual grows about linearly with ``gamma``, so
    ``gamma`` should be small against the typical squared per-sample cost: the default 0.01 suits
    unit-scale traces, and ``gamma ~ 0.01 * mean(t**2)`` others.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        Symmetric. Differentiable. Each trace costs three soft-DTW sweeps of ``n_time^2`` cells
        in ``2 n_time - 1`` steps.

    Args:
        predictions: Predicted traces, shape ``(..., n_time)``.
        targets: Observed traces, the same shape.
        gamma: The softmin temperature, positive; smaller is closer to hard DTW. Static under
            ``jax.jit``.

    Returns:
        The mean soft-DTW divergence over traces, a scalar. 0.0 for identical inputs.

    Raises:
        ValueError: If ``gamma`` is not positive.

    Examples:
        >>> import jax.numpy as jnp
        >>> d = jnp.sin(jnp.linspace(0, 10, 64))
        >>> float(seismic_soft_dtw_misfit(d, d))
        0.0
    """
    if not gamma > 0:
        msg = f"seismic_soft_dtw_misfit needs a positive temperature gamma, got {gamma!r}"
        raise ValueError(msg)
    pred, target = _inexact_traces(predictions, targets)

    def divergence(p: jax.Array, t: jax.Array) -> jax.Array:
        own = 0.5 * (_soft_dtw(p, p, gamma) + _soft_dtw(t, t, gamma))
        return jnp.maximum(_soft_dtw(p, t, gamma) - own, 0.0)

    return jnp.mean(jax.vmap(divergence)(pred, target))


def _hilbert_analytic_signal(traces: jax.Array) -> jax.Array:
    """Compute the discrete-time analytic signal via Marple (1999) FFT Hilbert multiplier."""
    n_time = traces.shape[-1]
    dtype = traces.dtype
    spectrum = jnp.fft.fft(traces, axis=-1)
    h = jnp.zeros((n_time,), dtype=dtype)
    if n_time % 2 == 0:
        h = h.at[0].set(jnp.ones((), dtype=dtype))
        h = h.at[n_time // 2].set(jnp.ones((), dtype=dtype))
        h = h.at[1 : n_time // 2].set(jnp.asarray(2.0, dtype=dtype))
    else:
        h = h.at[0].set(jnp.ones((), dtype=dtype))
        h = h.at[1 : (n_time + 1) // 2].set(jnp.asarray(2.0, dtype=dtype))
    return jnp.fft.ifft(spectrum * h.astype(spectrum.dtype), axis=-1)


_ENVELOPE_ENERGY_POWER = 2.0


def _trace_envelope_power(traces: jax.Array, power: float) -> jax.Array:
    """Compute smooth instantaneous envelope ``|z|^power`` with zero-safe reverse AD."""
    analytic = _hilbert_analytic_signal(traces)
    re = jnp.real(analytic)
    im = jnp.imag(analytic)
    mag_sq = re * re + im * im
    if power == _ENVELOPE_ENERGY_POWER:
        return mag_sq
    env = safe_sqrt(mag_sq)
    if power == 1.0:
        return env
    zero = jnp.zeros((), dtype=traces.dtype)
    one = jnp.ones((), dtype=traces.dtype)
    is_zero = env == zero
    safe_env = jnp.where(is_zero, one, env)
    return jnp.where(is_zero, zero, safe_env ** jnp.asarray(power, dtype=traces.dtype))


def seismic_envelope_misfit(  # noqa: DOC502  # shape mismatch raised by _prepare_arrays
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    power: float = 1.0,
) -> jax.Array:
    """Instantaneous Hilbert-envelope L2 misfit for cycle-skip-resistant FWI.

    Computes the discrete analytic signal (Marple 1999) via FFT along the time axis and
    measures ``mean((E(predictions)^power - E(targets)^power)^2)`` (Bozdag, Trampert &
    Tromp 2011; Wu, Luo & Wu 2014). Comparing low-frequency envelopes widens the basin of
    attraction before switching to raw waveform L2 inversion.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        Symmetric. Differentiable everywhere (uses ``substrax.math.safe_sqrt`` at zero).

    Args:
        predictions: Predicted traces, shape ``(..., n_time)``.
        targets: Observed traces, the same shape.
        power: Positive envelope exponent (``1.0`` for amplitude envelope, ``2.0`` for
            instantaneous energy envelope).

    Returns:
        Mean squared envelope difference across all traces and time samples.

    Raises:
        ValueError: If shapes differ or ``power`` is not finite and positive.
    """
    if not (math.isfinite(power) and power > 0.0):
        msg = f"seismic_envelope_misfit requires finite power > 0, got {power!r}"
        raise ValueError(msg)
    pred, target = _inexact_traces(predictions, targets)
    env_p = _trace_envelope_power(pred, power)
    env_t = _trace_envelope_power(target, power)
    return jnp.mean(jnp.square(env_p - env_t))


def _pow2_exponent(scale: jax.Array) -> jax.Array:
    """Return exact integer ``k`` for power-of-two ``scale = 2**k`` under ``stop_gradient``."""
    return jax.lax.stop_gradient(frexp(scale)[1] - jnp.int32(1))


def _awi_unit_energy(
    p_unit: jax.Array,
    d_unit: jax.Array,
    *,
    dt: float,
    reg: float,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    """Evaluate unit-scaled AWI matching-filter lag energy ``sum((tau_u * v_u)^2)``."""
    dtype = p_unit.dtype
    n_time = p_unit.shape[-1]
    fft_len = 1 << max(2 * n_time - 2, 0).bit_length()
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    tiny = jnp.asarray(float(jnp.finfo(dtype).tiny), dtype=dtype)
    reg_arr = jnp.asarray(reg, dtype=dtype)

    p_hat = jnp.fft.rfft(p_unit, n=fft_len, axis=-1)
    d_hat = jnp.fft.rfft(d_unit, n=fft_len, axis=-1)
    p_pow = jnp.real(p_hat) ** 2 + jnp.imag(p_hat) ** 2
    p_max = jnp.max(p_pow, axis=-1, keepdims=True)
    has_signal = p_max[:, 0] > zero
    mu = jnp.maximum(reg_arr * p_max, tiny)
    denom = jnp.where(has_signal[:, None], p_pow + mu, one)
    v_hat = jnp.where(
        has_signal[:, None],
        jnp.conj(p_hat) * d_hat / denom.astype(p_hat.dtype),
        jnp.zeros_like(p_hat),
    )
    v_time = jnp.fft.irfft(v_hat, n=fft_len, axis=-1)
    v_scale = _per_sample_pow2_divisor(v_time)
    v_unit = v_time / v_scale[:, None]

    idx = jnp.arange(fft_len, dtype=jnp.int32)
    signed_lags = jnp.where(idx <= fft_len // 2, idx, idx - fft_len).astype(dtype)
    tau = signed_lags * jnp.asarray(dt, dtype=dtype)
    tau_scale = pow2_divisor(jnp.max(jnp.abs(tau)))
    tau_unit = tau / tau_scale
    weighted_unit = jnp.sum(jnp.square(tau_unit[None, :] * v_unit), axis=-1)
    return weighted_unit, (v_unit, v_scale, tau_scale, has_signal)


@functools.partial(jax.custom_jvp, nondiff_argnums=(2, 3))
def _awi_unnormalized_per_trace(
    pred: jax.Array,
    target: jax.Array,
    dt: float,
    reg: float,
) -> jax.Array:
    """Scale-safe unnormalized per-trace AWI misfit ``0.5 * ||tau * v||_2^2`` via ``ldexp``."""
    dtype = pred.dtype
    zero = jnp.zeros((), dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    p_scale = _per_sample_pow2_divisor(pred)
    d_scale = _per_sample_pow2_divisor(target)
    weighted_unit, (_, v_scale, tau_scale, has_signal) = _awi_unit_energy(
        pred / p_scale[:, None], target / d_scale[:, None], dt=dt, reg=reg
    )
    e_total = jnp.where(
        has_signal,
        _pow2_exponent(d_scale)
        - _pow2_exponent(p_scale)
        + _pow2_exponent(tau_scale)
        + _pow2_exponent(v_scale),
        jnp.int32(0),
    )
    amp = jnp.ldexp(safe_sqrt(weighted_unit), e_total)
    return jnp.where(has_signal, half * jnp.square(amp), zero)


@functools.partial(_awi_unnormalized_per_trace.defjvp, symbolic_zeros=True)
def _awi_unnormalized_per_trace_jvp(
    dt: float,
    reg: float,
    primals: tuple[jax.Array, jax.Array],
    tangents: tuple[jax.Array | SymbolicZero, jax.Array | SymbolicZero],
) -> tuple[jax.Array, jax.Array]:
    """Compute unit-scale partials and rescale by exact powers of two via ``jnp.ldexp``."""
    pred, target = primals
    pred_dot, target_dot = tangents
    dtype = pred.dtype
    zero = jnp.zeros((), dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    p_scale = _per_sample_pow2_divisor(pred)
    d_scale = _per_sample_pow2_divisor(target)
    p_unit = pred / p_scale[:, None]
    d_unit = target / d_scale[:, None]

    weighted_unit, vjp_fn, (_, v_scale, tau_scale, has_signal) = jax.vjp(
        lambda pu, du: _awi_unit_energy(pu, du, dt=dt, reg=reg),
        p_unit,
        d_unit,
        has_aux=True,
    )
    e_p = _pow2_exponent(p_scale)
    e_d = _pow2_exponent(d_scale)
    e_total = jnp.where(
        has_signal,
        e_d - e_p + _pow2_exponent(tau_scale) + _pow2_exponent(v_scale),
        jnp.int32(0),
    )
    amp = jnp.ldexp(safe_sqrt(weighted_unit), e_total)
    primal_out = jnp.where(has_signal, half * jnp.square(amp), zero)

    need_p = not isinstance(pred_dot, SymbolicZero)
    need_d = not isinstance(target_dot, SymbolicZero)
    if not need_p and not need_d:
        return primal_out, jnp.zeros_like(primal_out)

    g_p_unit, g_d_unit = vjp_fn(jnp.ones_like(weighted_unit))
    tangent_out = jnp.zeros_like(primal_out)
    if need_p:
        exp_p = jnp.where(has_signal, jnp.int32(2) * e_total - e_p, jnp.int32(0))
        g_p = jnp.ldexp(half * g_p_unit, exp_p[:, None])
        tangent_out = tangent_out + jnp.sum(g_p * pred_dot, axis=-1)
    if need_d:
        exp_d = jnp.where(has_signal, jnp.int32(2) * e_total - e_d, jnp.int32(0))
        g_d = jnp.ldexp(half * g_d_unit, exp_d[:, None])
        tangent_out = tangent_out + jnp.sum(g_d * target_dot, axis=-1)
    return primal_out, jnp.where(has_signal, tangent_out, zero)


def seismic_awi_misfit(  # noqa: DOC502  # shape mismatch raised by _prepare_arrays
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    reg: float = 1e-2,
    dt: float = 1.0,
    normalized: bool = True,
) -> jax.Array:
    """Adaptive Waveform Inversion (AWI) Wiener matching-filter misfit.

    Implements Warner & Guasch (2016, *Geophysics* 81(6), R429-R445) and Symes (2024):
    for each trace pair ``(p, d)``, solves the circulant (FFT) Tikhonov deconvolution
    ``V(w) = conj(P(w)) D(w) / (|P(w)|^2 + reg * max|P|^2)`` on a zero-padded grid
    ``L >= 2 * n_time - 1`` (preventing circular wrap-around), transforms to time-lag
    filter ``v(tau)``, and penalizes energy away from zero lag via
    ``0.5 * sum((tau * v)^2) / sum(v^2)`` (when ``normalized=True``) or
    ``0.5 * sum((tau * v)^2)``. Traces where ``predictions`` or ``targets`` is identically
    zero score ``0.0`` and remain included in the batch mean.

    All traces, time lags, and matching filters are rescaled by exact powers of two before
    FFT and rescaled back via ``jnp.ldexp`` inside a ``custom_jvp`` rule for the
    unnormalized branch, keeping values and gradients accurate across extreme amplitude
    ratios down to the working dtype's normal-number representability limit (in ``float32``,
    exact gradient entries smaller than ``~1.18e-38`` flush to subnormal/zero).

    Note:
        Direction: LOWER (0.0 = delta matching filter at zero lag).
        Range: [0, inf).
        Not symmetric (deconvolves ``predictions`` into ``targets``). Differentiable.

    Args:
        predictions: Predicted traces, shape ``(..., n_time)``.
        targets: Observed traces, the same shape.
        reg: Positive relative water-level regularization fraction of ``max(|P|^2)``.
        dt: Positive sample spacing used to weight time lags ``tau = k * dt``.
        normalized: Whether to normalize by matching-filter energy ``sum(v^2)``
            (Warner & Guasch 2016, Eq. 7).

    Returns:
        Mean AWI misfit over all traces, a scalar.

    Raises:
        ValueError: If shapes differ, ``reg`` is non-positive, or ``dt`` is non-positive.
    """
    if not (math.isfinite(reg) and reg > 0.0):
        msg = f"seismic_awi_misfit requires finite reg > 0, got {reg!r}"
        raise ValueError(msg)
    if not (math.isfinite(dt) and dt > 0.0):
        msg = f"seismic_awi_misfit requires finite dt > 0, got {dt!r}"
        raise ValueError(msg)

    pred, target = _inexact_traces(predictions, targets)
    dtype = pred.dtype
    zero = jnp.zeros((), dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    tiny = jnp.asarray(float(jnp.finfo(dtype).tiny), dtype=dtype)

    finite_trace = jnp.all(jnp.isfinite(pred), axis=-1) & jnp.all(jnp.isfinite(target), axis=-1)
    safe_pred = jnp.where(finite_trace[:, None], pred, zero)
    safe_target = jnp.where(finite_trace[:, None], target, zero)

    if not normalized:
        per_trace = _awi_unnormalized_per_trace(safe_pred, safe_target, float(dt), float(reg))
        return jnp.mean(nan_when_false(finite_trace, per_trace))

    p_scale = _per_sample_pow2_divisor(safe_pred)[:, None]
    d_scale = _per_sample_pow2_divisor(safe_target)[:, None]
    weighted_unit, (v_unit, _, tau_scale, has_signal) = _awi_unit_energy(
        safe_pred / p_scale, safe_target / d_scale, dt=float(dt), reg=float(reg)
    )
    v_unit_norm = scaled_norm(v_unit, axis=-1)
    active = finite_trace & has_signal & (v_unit_norm > tiny)
    safe_v_norm = jnp.where(active, v_unit_norm, one)
    ratio_unit = safe_sqrt(weighted_unit) / safe_v_norm
    per_trace = jnp.where(active, half * jnp.square(tau_scale * ratio_unit), zero)
    return jnp.mean(nan_when_false(finite_trace, per_trace))


_UOT_NORMALIZATIONS = ("softplus_split", "softplus", "nonnegative")


def _validate_uot_misfit_args(
    normalization: str,
    b: float,
    epsilon: float,
    rho: float,
    dt: float,
    max_iterations: int,
    tol: float,
) -> int:
    """Validate hyperparameters for :func:`seismic_unbalanced_ot_misfit`."""
    if normalization not in _UOT_NORMALIZATIONS:
        msg = f"normalization must be one of {_UOT_NORMALIZATIONS}, got {normalization!r}"
        raise ValueError(msg)
    for name, val in (("b", b), ("epsilon", epsilon), ("rho", rho), ("dt", dt), ("tol", tol)):
        if not (math.isfinite(val) and val > 0.0):
            msg = f"seismic_unbalanced_ot_misfit requires finite {name} > 0, got {val!r}"
            raise ValueError(msg)
    return validate_positive_int(max_iterations, "max_iterations")


def seismic_unbalanced_ot_misfit(  # noqa: DOC502, PLR0913  # validation in helper
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    epsilon: float = 0.05,
    rho: float = 1.0,
    dt: float = 1.0,
    normalization: str = "softplus_split",
    b: float = 1.0,
    max_iterations: int = 500,
    tol: float = 1e-6,
) -> jax.Array:
    """Unbalanced Sinkhorn divergence misfit on seismic traces (KL marginal relaxation).

    Implements entropic unbalanced optimal transport for FWI (Chizat et al. 2018;
    Sejourne et al. 2019; Wang, Dong & Yang 2026) on the 1-D quadratic time-axis ground
    cost ``C_ij = 0.5 * ((i - j) * dt)^2``. Unlike balanced Wasserstein-2, KL marginal
    relaxation (``rho``) accommodates amplitude/mass mismatch without forcing global
    trace normalization that distorts relative event amplitudes.

    **Normalizations:**

    - ``"softplus_split"`` (default): splits signed traces into strictly positive channels
      ``softplus(b * s)`` and ``softplus(-b * s)`` and sums their unbalanced Sinkhorn
      divergences — symmetric, polarity-preserving, and zero iff ``predictions == targets``.
    - ``"softplus"``: single strictly positive channel ``softplus(b * s)``.
    - ``"nonnegative"``: uses already non-negative traces directly (e.g. envelopes).

    Note:
        Direction: LOWER (0.0 = identical traces).
        Range: [0, inf).
        Symmetric. Differentiable via dual envelope theorem inside
        :func:`~calibrax.metrics.functional.divergence.unbalanced_sinkhorn_divergence`.

    Args:
        predictions: Predicted traces, shape ``(..., n_time)``.
        targets: Observed traces, the same shape.
        epsilon: Positive entropic regularization strength.
        rho: Positive KL marginal relaxation weight (smaller tolerates larger mass mismatch).
        dt: Positive sample spacing on the time grid.
        normalization: Trace-to-measure transform (``"softplus_split"``, ``"softplus"``,
            or ``"nonnegative"``).
        b: Positive softplus scale parameter (used by ``"softplus_split"`` and ``"softplus"``).
        max_iterations: Maximum log-domain unbalanced Sinkhorn iterations.
        tol: Positive dual convergence tolerance.

    Returns:
        Mean unbalanced Sinkhorn divergence over traces, a scalar.

    Raises:
        ValueError: If shapes differ or any hyperparameter is invalid.
    """
    valid_max_iterations = _validate_uot_misfit_args(
        normalization, b, epsilon, rho, dt, max_iterations, tol
    )
    pred, target = _inexact_traces(predictions, targets)
    dtype = pred.dtype
    n_time = pred.shape[-1]
    t_grid = jnp.arange(n_time, dtype=dtype) * jnp.asarray(dt, dtype=dtype)
    diff = t_grid[:, None] - t_grid[None, :]
    cost = jnp.asarray(0.5, dtype=dtype) * (diff * diff)
    b_arr = jnp.asarray(b, dtype=dtype)

    eps_arr = jnp.asarray(epsilon, dtype=dtype)
    rho_arr = jnp.asarray(rho, dtype=dtype)

    def _div_pair(mu: jax.Array, nu: jax.Array) -> jax.Array:
        return _unbalanced_sinkhorn_cost_divergence(
            cost,
            cost,
            cost,
            mu,
            nu,
            epsilon=eps_arr,
            rho=rho_arr,
            max_iter=valid_max_iterations,
            threshold=tol,
        )

    if normalization == "softplus_split":
        p_pos, t_pos = jax.nn.softplus(b_arr * pred), jax.nn.softplus(b_arr * target)
        p_neg, t_neg = jax.nn.softplus(-b_arr * pred), jax.nn.softplus(-b_arr * target)
        d_pos = jax.vmap(_div_pair)(p_pos, t_pos)
        d_neg = jax.vmap(_div_pair)(p_neg, t_neg)
        return jnp.mean(d_pos + d_neg)
    if normalization == "softplus":
        return jnp.mean(
            jax.vmap(_div_pair)(jax.nn.softplus(b_arr * pred), jax.nn.softplus(b_arr * target))
        )
    return jnp.mean(jax.vmap(_div_pair)(pred, target))
