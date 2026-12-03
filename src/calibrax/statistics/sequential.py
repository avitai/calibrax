"""Anytime-valid confidence sequences for bounded ``[0, 1]`` observation streams.

Implements JAX-traceable sequential confidence sequences via ``jax.lax.scan``
for safe continuous monitoring and optional stopping:

- :func:`empirical_bernstein_cs`: Predictable plug-in empirical Bernstein
  confidence sequence (Howard et al., *Annals of Statistics* 2021; Waudby-Smith
  & Ramdas, *JRSS-B* 2024, Theorem 2).
- :func:`hedged_betting_cs`: Hedged capital / betting confidence sequence over
  a candidate-mean grid (Waudby-Smith & Ramdas, *JRSS-B* 2024, Theorem 3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import lax
from jax.typing import ArrayLike


_MIN_GRID_SIZE = 3


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class ConfidenceSequenceResult:
    """Running anytime-valid confidence sequence bounds and sample means.

    Attributes:
        lower: Monotonically non-decreasing lower confidence bounds in ``[0, 1]`` of shape ``(T,)``.
        upper: Monotonically non-increasing upper confidence bounds in ``[0, 1]`` of shape ``(T,)``.
        running_mean: Running unweighted sample mean ``(1/t) sum_{i=1}^t X_i`` of shape ``(T,)``.
    """

    lower: jax.Array
    upper: jax.Array
    running_mean: jax.Array


def _validate_cs_params(*, alpha: float, c_max: float) -> None:
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        msg = f"alpha must be finite and in (0, 1), got {alpha}"
        raise ValueError(msg)
    if not (math.isfinite(c_max) and 0.0 < c_max < 1.0):
        msg = f"c_max must be finite and in (0, 1), got {c_max}"
        raise ValueError(msg)


def _prepare_unit_stream(values: ArrayLike) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Validate and cast a 1-D stream of bounded ``[0, 1]`` observations."""
    raw = jnp.asarray(values).ravel()
    out_dtype = jnp.result_type(raw.dtype, jnp.float32)
    x = raw.astype(out_dtype)
    zero = jnp.asarray(0.0, dtype=out_dtype)
    one = jnp.asarray(1.0, dtype=out_dtype)
    invalid = jnp.any(jnp.isnan(x) | (x < zero) | (x > one))
    safe_x = jnp.where(jnp.isnan(x), jnp.asarray(0.5, dtype=out_dtype), jnp.clip(x, zero, one))
    return safe_x, invalid, jnp.asarray(0.0, dtype=out_dtype)


def _predictable_moments(safe_x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute predictable prior mean, prior variance, and running sample mean."""
    dtype = safe_x.dtype
    n = safe_x.size
    steps = jnp.arange(1, n + 1, dtype=dtype)
    cum_sum = jnp.cumsum(safe_x)
    running_mean = cum_sum / steps

    prior_sum = jnp.concatenate([jnp.zeros((1,), dtype=dtype), cum_sum[:-1]])
    mu_hat = (jnp.asarray(0.5, dtype=dtype) + prior_sum) / steps

    sq_dev = (safe_x - mu_hat) ** 2
    cum_sq_dev = jnp.cumsum(sq_dev)
    prior_sq_dev = jnp.concatenate([jnp.zeros((1,), dtype=dtype), cum_sq_dev[:-1]])
    sigma_sq_hat = (jnp.asarray(0.25, dtype=dtype) + prior_sq_dev) / steps
    return mu_hat, sigma_sq_hat, running_mean


def empirical_bernstein_cs(  # noqa: DOC502  # _validate_cs_params raises ValueError
    values: ArrayLike,
    *,
    alpha: float = 0.05,
    c_max: float = 0.5,
) -> ConfidenceSequenceResult:
    """Anytime-valid predictable plug-in empirical Bernstein confidence sequence.

    Follows Waudby-Smith & Ramdas (*JRSS-B* 2024, Theorem 2; Howard et al.,
    *Annals of Statistics* 2021) for bounded observations ``X_t in [0, 1]``.
    Guarantees ``P(exists t >= 1: mu not in [L_t, U_t]) <= alpha`` under
    arbitrary optional stopping. Fully compatible with ``jax.jit`` and ``jax.vmap``.
    Any observation outside ``[0, 1]`` or ``NaN`` yields ``NaN`` arrays.

    Args:
        values: 1-D sequence of observations in ``[0, 1]``.
        alpha: Two-sided miscoverage budget in ``(0, 1)`` (default ``0.05``).
        c_max: Upper truncation cap on predictable step sizes ``lambda_t`` in ``(0, 1)``
            (default ``0.5``).

    Returns:
        :class:`ConfidenceSequenceResult` with running ``lower``, ``upper``, and ``running_mean``.

    Raises:
        ValueError: If ``alpha`` or ``c_max`` is outside ``(0, 1)``.
    """
    _validate_cs_params(alpha=alpha, c_max=c_max)
    safe_x, invalid, _ = _prepare_unit_stream(values)
    dtype = safe_x.dtype
    if safe_x.size == 0:
        empty = jnp.zeros((0,), dtype=dtype)
        return ConfidenceSequenceResult(lower=empty, upper=empty, running_mean=empty)

    mu_hat, sigma_sq_hat, running_mean = _predictable_moments(safe_x)
    steps = jnp.arange(1, safe_x.size + 1, dtype=dtype)
    log_term = jnp.asarray(math.log(2.0 / alpha), dtype=dtype)
    lam_cap = jnp.asarray(c_max, dtype=dtype)

    denom = jnp.maximum(sigma_sq_hat * steps * jnp.log1p(steps), jnp.asarray(1e-12, dtype=dtype))
    lam = jnp.minimum(lam_cap, jnp.sqrt(jnp.asarray(2.0, dtype=dtype) * log_term / denom))
    psi_e = -jnp.log1p(-lam) - lam

    # Accumulate via scan for clean XLA fusion and numerical stability.
    def _scan_step(
        carry: tuple[jax.Array, jax.Array, jax.Array],
        inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        sum_lam, sum_lam_x, sum_v_psi = carry
        x_t, mu_t, lam_t, psi_t = inputs
        sum_lam = sum_lam + lam_t
        sum_lam_x = sum_lam_x + lam_t * x_t
        sum_v_psi = sum_v_psi + ((x_t - mu_t) ** 2) * psi_t
        center = sum_lam_x / sum_lam
        radius = (log_term + sum_v_psi) / sum_lam
        return (sum_lam, sum_lam_x, sum_v_psi), (center - radius, center + radius)

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    init = (zero, zero, zero)
    _, (raw_lo, raw_hi) = lax.scan(_scan_step, init, (safe_x, mu_hat, lam, psi_e))

    lower = lax.cummax(jnp.clip(raw_lo, zero, one), axis=0)
    upper = lax.cummin(jnp.clip(raw_hi, zero, one), axis=0)
    lower = jnp.minimum(lower, upper)

    nan_arr = jnp.full_like(lower, jnp.nan)
    return ConfidenceSequenceResult(
        lower=jnp.where(invalid, nan_arr, lower),
        upper=jnp.where(invalid, nan_arr, upper),
        running_mean=jnp.where(invalid, nan_arr, running_mean),
    )


def hedged_betting_cs(
    values: ArrayLike,
    *,
    alpha: float = 0.05,
    grid_size: int = 201,
    theta: float = 0.5,
    c_max: float = 0.5,
) -> ConfidenceSequenceResult:
    """Anytime-valid hedged capital (betting) confidence sequence over a candidate-mean grid.

    Follows Waudby-Smith & Ramdas (*JRSS-B* 2024, Section 4, Theorem 3), maintaining
    the hedged log-capital process ``K_t(m) = theta * K_t^+(m) + (1 - theta) * K_t^-(m)``
    across a uniform grid ``m in [0, 1]`` and intersecting the non-rejected confidence
    sets ``{m : log K_t(m) < log(1 / alpha)}`` over time. Compatible with ``jax.jit``
    (with ``grid_size`` static) and ``jax.vmap``.

    Args:
        values: 1-D sequence of observations in ``[0, 1]``.
        alpha: Two-sided miscoverage budget in ``(0, 1)`` (default ``0.05``).
        grid_size: Number of uniform candidate-mean grid points in ``[0, 1]`` (``>= 3``).
        theta: Weight on the positive-side betting wealth in ``(0, 1)`` (default ``0.5``).
        c_max: Betting truncation parameter in ``(0, 1)`` (default ``0.5``).

    Returns:
        :class:`ConfidenceSequenceResult` with running ``lower``, ``upper``, and ``running_mean``.

    Raises:
        ValueError: If ``alpha``, ``theta``, ``c_max`` are outside ``(0, 1)``, or
            ``grid_size < 3``.
    """
    _validate_cs_params(alpha=alpha, c_max=c_max)
    if grid_size < _MIN_GRID_SIZE:
        msg = f"grid_size must be at least {_MIN_GRID_SIZE}, got {grid_size}"
        raise ValueError(msg)
    if not (math.isfinite(theta) and 0.0 < theta < 1.0):
        msg = f"theta must be finite and in (0, 1), got {theta}"
        raise ValueError(msg)

    safe_x, invalid, _ = _prepare_unit_stream(values)
    dtype = safe_x.dtype
    if safe_x.size == 0:
        empty = jnp.zeros((0,), dtype=dtype)
        return ConfidenceSequenceResult(lower=empty, upper=empty, running_mean=empty)

    _, sigma_sq_hat, running_mean = _predictable_moments(safe_x)
    steps = jnp.arange(1, safe_x.size + 1, dtype=dtype)
    log_2_over_alpha = jnp.asarray(math.log(2.0 / alpha), dtype=dtype)
    threshold = jnp.asarray(math.log(1.0 / alpha), dtype=dtype)
    log_theta = jnp.asarray(math.log(theta), dtype=dtype)
    log_one_minus_theta = jnp.asarray(math.log1p(-theta), dtype=dtype)
    c_val = jnp.asarray(c_max, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    denom = jnp.maximum(sigma_sq_hat * steps * jnp.log1p(steps), jnp.asarray(1e-12, dtype=dtype))
    base_lam = jnp.sqrt(jnp.asarray(2.0, dtype=dtype) * log_2_over_alpha / denom)

    grid = jnp.linspace(zero, one, grid_size, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    safe_m = jnp.where(grid > zero, grid, one)
    safe_one_minus_m = jnp.where(grid < one, one - grid, one)
    # As m -> 0+, 1 + lam*(X - 0) >= 1 for any lam > 0, so the upper cap c/m -> +inf.
    # Symmetrically as m -> 1-, 1 - lam*(X - 1) >= 1 for any lam > 0, so c/(1-m) -> +inf.
    max_lam_plus = jnp.where(grid > zero, c_val / safe_m, inf)
    max_lam_minus = jnp.where(grid < one, c_val / safe_one_minus_m, inf)

    def _scan_step(
        carry: tuple[jax.Array, jax.Array, jax.Array],
        inputs: tuple[jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        log_k_plus, log_k_minus, active = carry
        x_t, lam_base_t = inputs
        lam_plus = jnp.minimum(lam_base_t, max_lam_plus)
        lam_minus = jnp.minimum(lam_base_t, max_lam_minus)
        diff = x_t - grid
        # Clamp strictly above -1 + eps for safe log1p at boundary points.
        min_arg = jnp.asarray(-1.0 + 1e-7, dtype=dtype)
        log_k_plus = log_k_plus + jnp.log1p(jnp.maximum(lam_plus * diff, min_arg))
        log_k_minus = log_k_minus + jnp.log1p(jnp.maximum(-lam_minus * diff, min_arg))
        log_k = jnp.logaddexp(log_theta + log_k_plus, log_one_minus_theta + log_k_minus)
        active = active & (log_k < threshold)
        has_any = jnp.any(active)
        lo_t = jnp.where(has_any, jnp.min(jnp.where(active, grid, one)), running_mean[-1])
        hi_t = jnp.where(has_any, jnp.max(jnp.where(active, grid, zero)), running_mean[-1])
        return (log_k_plus, log_k_minus, active), (lo_t, hi_t)

    init_zeros = jnp.zeros((grid_size,), dtype=dtype)
    init_active = jnp.ones((grid_size,), dtype=bool)
    _, (raw_lo, raw_hi) = lax.scan(
        _scan_step, (init_zeros, init_zeros, init_active), (safe_x, base_lam)
    )

    lower = lax.cummax(jnp.clip(raw_lo, zero, one), axis=0)
    upper = lax.cummin(jnp.clip(raw_hi, zero, one), axis=0)
    lower = jnp.minimum(lower, upper)

    nan_arr = jnp.full_like(lower, jnp.nan)
    return ConfidenceSequenceResult(
        lower=jnp.where(invalid, nan_arr, lower),
        upper=jnp.where(invalid, nan_arr, upper),
        running_mean=jnp.where(invalid, nan_arr, running_mean),
    )
