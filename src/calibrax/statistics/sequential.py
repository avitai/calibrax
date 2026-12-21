"""Anytime-valid confidence sequences, finite-sample risk bounds, and calibration e-processes.

Implements JAX-traceable sequential inference and distribution-free upper risk bounds:

- :func:`empirical_bernstein_cs`: Predictable plug-in empirical Bernstein
  confidence sequence (Howard et al., *Annals of Statistics* 2021; Waudby-Smith
  & Ramdas, *JRSS-B* 2024, Theorem 2).
- :func:`hedged_betting_cs`: Hedged capital / betting confidence sequence over
  a candidate-mean grid (Waudby-Smith & Ramdas, *JRSS-B* 2024, Theorem 3).
- :func:`wsr_upper_bound`: One-sided Waudby-Smith-Ramdas betting upper confidence
  bound for bounded ``[0, 1]`` losses (Waudby-Smith & Ramdas 2024; Bates et al.
  2021, *JACM* §3.2).
- :func:`hoeffding_bentkus_upper_bound`: Combined Hoeffding-Bentkus finite-sample
  upper risk bound via monotone bisection (Bates et al., *JACM* 2021, §3.1).
- :func:`calibration_e_process`: Lag-``h`` sequential probabilistic calibration
  e-process by arithmetic averaging of strided subsequence e-processes (Arnold,
  Henzi & Ziegel, *Annals of Applied Statistics* 2023).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.special import betainc
from jax.typing import ArrayLike
from substrax.solver import nan_when_false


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


# Minimum floating bit width for sequential scans and bisection precision.
_MIN_WORK_FLOAT_BITS = 32


def _floating_work_dtype(dtype: jnp.dtype) -> jnp.dtype:
    """Resolve floating working dtype without implicit mixed int/float promotion.

    Promotes integer and sub-32-bit floating inputs to ``float32`` (or ``float64``
    for 64-bit integers when ``jax_enable_x64`` is active) while preserving
    ``float32`` and ``float64`` under ``jax.numpy_dtype_promotion("strict")``.
    """
    if jnp.issubdtype(dtype, jnp.floating) and jnp.finfo(dtype).bits >= _MIN_WORK_FLOAT_BITS:
        return jnp.dtype(dtype)
    if dtype in (jnp.int64, jnp.uint64) and jax.config.jax_enable_x64:
        return jnp.dtype(jnp.float64)
    return jnp.dtype(jnp.float32)


def _prepare_unit_stream(values: ArrayLike) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Validate and cast a 1-D stream of bounded ``[0, 1]`` observations."""
    raw = jnp.asarray(values).ravel()
    out_dtype = _floating_work_dtype(raw.dtype)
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

    valid = ~invalid
    return ConfidenceSequenceResult(
        lower=nan_when_false(valid, lower),
        upper=nan_when_false(valid, upper),
        running_mean=nan_when_false(valid, running_mean),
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

    valid = ~invalid
    return ConfidenceSequenceResult(
        lower=nan_when_false(valid, lower),
        upper=nan_when_false(valid, upper),
        running_mean=nan_when_false(valid, running_mean),
    )


def _validate_unit_prob(value: float, name: str) -> None:
    if isinstance(value, bool) or not (math.isfinite(value) and 0.0 < value < 1.0):
        msg = f"{name} must be finite and in (0, 1), got {value}"
        raise ValueError(msg)


def _bernoulli_kl_upper(a: jax.Array, b: jax.Array) -> jax.Array:
    """One-sided Bernoulli KL ``h_1(a, b)`` for ``0 <= a < b <= 1`` (0 when ``a >= b``)."""
    dtype = a.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    strict = (a < b) & (b < one)
    a_pos = a > zero
    safe_a = jnp.where(strict & a_pos, a, one)
    safe_b = jnp.where(strict, b, jnp.asarray(0.5, dtype=dtype))
    safe_1ma = jnp.where(strict, one - a, one)
    safe_1mb = jnp.where(strict, one - b, jnp.asarray(0.5, dtype=dtype))
    term1 = jnp.where(strict & a_pos, safe_a * (jnp.log(safe_a) - jnp.log(safe_b)), zero)
    term2 = jnp.where(strict, safe_1ma * (jnp.log(safe_1ma) - jnp.log(safe_1mb)), zero)
    kl = term1 + term2
    return jnp.where((a < one) & (b >= one), inf, jnp.where(strict, kl, zero))


def hoeffding_bentkus_upper_bound(
    empirical_risk: ArrayLike,
    n: int,
    *,
    delta: float = 0.05,
) -> jax.Array:
    """Combined Hoeffding-Bentkus finite-sample upper risk bound (Bates et al., *JACM* 2021).

    Inverts the sharper of the Chernoff-Hoeffding KL tail and Bentkus's binomial
    tail bound (Bates et al. 2021, Section 3.1, Eq. 11-13)::

        p_HB(R; r_hat, n) = min(exp(-n * h_1(r_hat, R)), e * P(Bin(n, R) <= ceil(n * r_hat)))

    via fixed-iteration monotone bisection on ``[r_hat, 1]`` using
    ``jax.scipy.special.betainc``, so the bound is fully compatible with ``jax.jit``,
    ``jax.vmap``, ``jax.debug_nans(True)``, and ``jax.numpy_dtype_promotion("strict")``.

    Args:
        empirical_risk: Empirical average loss in ``[0, 1]`` (scalar or array).
        n: Positive calibration sample size ``n >= 1``.
        delta: Miscoverage level in ``(0, 1)`` (default ``0.05``).

    Returns:
        Upper confidence bound(s) in ``[0, 1]`` matching ``empirical_risk``'s shape,
        or ``NaN`` where ``empirical_risk`` is ``NaN`` or outside ``[0, 1]``.

    Raises:
        ValueError: If ``n < 1`` or ``delta`` is outside ``(0, 1)``.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        msg = f"n must be an integer >= 1, got {n}"
        raise ValueError(msg)
    _validate_unit_prob(delta, "delta")

    raw = jnp.asarray(empirical_risk)
    dtype = _floating_work_dtype(raw.dtype)
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    n_f = jnp.asarray(float(n), dtype=dtype)
    delta_f = jnp.asarray(delta, dtype=dtype)
    euler_e = jnp.asarray(math.e, dtype=dtype)

    r_raw = raw.astype(dtype)
    invalid = jnp.isnan(r_raw) | (r_raw < zero) | (r_raw > one)
    r_hat = jnp.where(invalid, zero, r_raw)
    k = jnp.minimum(jnp.ceil(n_f * r_hat), n_f)
    k_lt_n = k < n_f
    a_beta = jnp.where(k_lt_n, n_f - k, one)
    b_beta = jnp.where(k_lt_n, k + one, one)

    def _p_hb(r_cand: jax.Array) -> jax.Array:
        kl = _bernoulli_kl_upper(r_hat, r_cand)
        p_hoeffding = jnp.exp(-n_f * kl)
        # P(Bin(n, R) <= k) = I_{1 - R}(n - k, k + 1) for k < n, and 1 for k == n.
        p_bin = jnp.where(k_lt_n, betainc(a_beta, b_beta, one - r_cand), one)
        p_bentkus = jnp.minimum(one, euler_e * p_bin)
        return jnp.minimum(p_hoeffding, p_bentkus)

    n_iters = 54 if dtype == jnp.float64 else 30

    def _bisect_step(_i: int, bounds: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        lo, hi = bounds
        mid = lo + half * (hi - lo)
        satisfied = _p_hb(mid) <= delta_f
        return jnp.where(satisfied, lo, mid), jnp.where(satisfied, mid, hi)

    _, hi_final = lax.fori_loop(0, n_iters, _bisect_step, (r_hat, jnp.ones_like(r_hat)))
    return nan_when_false(~invalid, hi_final)


def wsr_upper_bound(
    losses: ArrayLike,
    *,
    delta: float = 0.05,
    grid_size: int = 201,
    c_max: float = 0.5,
) -> jax.Array:
    """One-sided Waudby-Smith-Ramdas betting upper risk bound for bounded ``[0, 1]`` losses.

    Follows Waudby-Smith & Ramdas (*JRSS-B* 2024) and Bates et al. (*JACM* 2021, §3.2):
    evaluates the one-sided capital supermartingale
    ``K_t(m) = prod_{i=1}^t (1 + lambda_i(m) * (m - L_i))`` across a uniform grid
    ``m in [0, 1]``, rejecting every ``m`` where ``max_{t <= n} log K_t(m) >= log(1 / delta)``.
    Adds one grid step ``1 / (grid_size - 1)`` (clamped to ``1.0``) to the largest
    non-rejected grid point so finite-grid discretization never undercovers.

    Args:
        losses: 1-D sequence of bounded losses in ``[0, 1]``.
        delta: One-sided miscoverage level in ``(0, 1)`` (default ``0.05``).
        grid_size: Number of uniform grid points in ``[0, 1]`` (``>= 3``).
        c_max: Betting truncation parameter in ``(0, 1)`` (default ``0.5``).

    Returns:
        Scalar upper confidence bound in ``[0, 1]``, ``1.0`` for empty losses, or
        ``NaN`` if any loss is ``NaN`` or outside ``[0, 1]``.

    Raises:
        ValueError: If ``delta`` or ``c_max`` is outside ``(0, 1)``, or ``grid_size < 3``.
    """
    _validate_unit_prob(delta, "delta")
    _validate_unit_prob(c_max, "c_max")
    if isinstance(grid_size, bool) or not isinstance(grid_size, int) or grid_size < _MIN_GRID_SIZE:
        msg = f"grid_size must be an integer >= {_MIN_GRID_SIZE}, got {grid_size}"
        raise ValueError(msg)

    safe_x, invalid, _ = _prepare_unit_stream(losses)
    dtype = safe_x.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    if safe_x.size == 0:
        return one

    _, sigma_sq_hat, _ = _predictable_moments(safe_x)
    steps = jnp.arange(1, safe_x.size + 1, dtype=dtype)
    log_inv_delta = jnp.asarray(math.log(1.0 / delta), dtype=dtype)
    c_val = jnp.asarray(c_max, dtype=dtype)

    denom = jnp.maximum(sigma_sq_hat * steps * jnp.log1p(steps), jnp.asarray(1e-12, dtype=dtype))
    base_lam = jnp.sqrt(jnp.asarray(2.0, dtype=dtype) * log_inv_delta / denom)

    grid = jnp.linspace(zero, one, grid_size, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    safe_one_minus_m = jnp.where(grid < one, one - grid, one)
    max_lam = jnp.where(grid < one, c_val / safe_one_minus_m, inf)
    min_arg = jnp.asarray(-1.0 + 1e-7, dtype=dtype)

    def _scan_step(
        carry: tuple[jax.Array, jax.Array],
        inputs: tuple[jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        log_k, active = carry
        x_t, lam_base_t = inputs
        lam = jnp.minimum(lam_base_t, max_lam)
        # Under H0: E[L] >= m, m - L_t has non-positive mean; lambda * (m - L_t) >= -c_max > -1.
        log_k = log_k + jnp.log1p(jnp.maximum(lam * (grid - x_t), min_arg))
        active = active & (log_k < log_inv_delta)
        return (log_k, active), None

    init_log_k = jnp.zeros((grid_size,), dtype=dtype)
    init_active = jnp.ones((grid_size,), dtype=jnp.bool_)
    (_, final_active), _ = lax.scan(_scan_step, (init_log_k, init_active), (safe_x, base_lam))

    has_any = jnp.any(final_active)
    max_unrejected = jnp.where(has_any, jnp.max(jnp.where(final_active, grid, zero)), zero)
    grid_step = jnp.asarray(1.0 / float(grid_size - 1), dtype=dtype)
    upper_bound = jnp.minimum(max_unrejected + grid_step, one)
    return nan_when_false(~invalid, upper_bound)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class CalibrationEProcessResult:
    """Running lag-``h`` sequential probabilistic calibration e-process output.

    Attributes:
        e_values: Lag-``h`` e-process values ``E_t`` of shape ``(T,)``.
        running_max: Running maximum ``max_{s <= t} E_s`` of shape ``(T,)``.
        rejected: Boolean indicator ``running_max >= 1 / alpha`` of shape ``(T,)``.
    """

    e_values: jax.Array
    running_max: jax.Array
    rejected: jax.Array


def calibration_e_process(
    pit_values: ArrayLike,
    *,
    lag: int = 1,
    alpha: float = 0.05,
    c_max: float = 0.5,
) -> CalibrationEProcessResult:
    """Lag-``h`` sequential probabilistic calibration e-process (Arnold, Henzi & Ziegel 2023).

    Tests auto-calibration of ``h``-step-ahead PIT values ``u_1, ..., u_T in [0, 1]``
    under arbitrary optional stopping (Arnold, Henzi & Ziegel, *Annals of Applied
    Statistics* 2023, Theorem 3.1). Partitions the stream into ``h`` strided
    subsequences ``{u_{r + k*h}}`` (each a martingale difference sequence under lag-``h``
    auto-calibration), runs a hedged predictable polynomial e-process sensitive to both
    mean bias (``g_1(u) = 2u - 1``) and dispersion (``g_2(u) = 6u^2 - 6u + 1``) on
    each subsequence, and combines them by exact arithmetic averaging
    ``E_t = (1 / h) * sum_{r=0}^{h-1} E_t^(r)``.

    Guarantees ``P(exists t >= 1: E_t >= 1 / alpha) <= alpha`` under lag-``h``
    auto-calibration.

    Args:
        pit_values: 1-D sequence of PIT values in ``[0, 1]``.
        lag: Forecast horizon ``h >= 1`` (default ``1``).
        alpha: Anytime Type-I error budget in ``(0, 1)`` (default ``0.05``).
        c_max: Upper cap on predictable betting fractions in ``(0, 1)`` (default ``0.5``).

    Returns:
        :class:`CalibrationEProcessResult` with ``e_values``, ``running_max``, and ``rejected``.

    Raises:
        ValueError: If ``lag < 1`` or ``alpha`` / ``c_max`` are outside ``(0, 1)``.
    """
    if isinstance(lag, bool) or not isinstance(lag, int) or lag < 1:
        msg = f"lag must be an integer >= 1, got {lag}"
        raise ValueError(msg)
    _validate_unit_prob(alpha, "alpha")
    _validate_unit_prob(c_max, "c_max")

    safe_u, invalid, _ = _prepare_unit_stream(pit_values)
    dtype = safe_u.dtype
    if safe_u.size == 0:
        empty_f = jnp.zeros((0,), dtype=dtype)
        return CalibrationEProcessResult(
            e_values=empty_f,
            running_max=empty_f,
            rejected=jnp.zeros((0,), dtype=jnp.bool_),
        )

    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    six = jnp.asarray(6.0, dtype=dtype)
    c_val = jnp.asarray(c_max, dtype=dtype)
    log_four = jnp.asarray(math.log(4.0), dtype=dtype)
    log_lag = jnp.asarray(math.log(float(lag)), dtype=dtype)
    threshold = jnp.asarray(1.0 / alpha, dtype=dtype)

    # 4 centered test functions in [-1, 1] with E[g(U)] = 0 for U ~ Uniform(0, 1):
    # +g1, -g1 (location/bias) and +g2, -g2 (under-/over-dispersion).
    g1 = two * safe_u - one
    g2 = six * safe_u * safe_u - six * safe_u + one
    signals = jnp.stack([g1, -g1, g2, -g2], axis=-1)  # (T, 4)
    residues = jnp.arange(safe_u.size, dtype=jnp.int32) % jnp.int32(lag)

    def _scan_step(
        carry: tuple[jax.Array, jax.Array, jax.Array],
        inputs: tuple[jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], jax.Array]:
        log_e_comp, sum_g, sum_g2 = carry  # each shape (lag, 4)
        sig_t, r_t = inputs
        # Predictable bet using ONLY observations strictly before t in residue class r_t.
        lam = jnp.clip(sum_g[r_t] / (one + sum_g2[r_t]), zero, c_val)
        next_log_r = log_e_comp[r_t] + jnp.log1p(lam * sig_t)
        log_e_comp = log_e_comp.at[r_t].set(next_log_r)
        sum_g = sum_g.at[r_t].set(sum_g[r_t] + sig_t)
        sum_g2 = sum_g2.at[r_t].set(sum_g2[r_t] + sig_t * sig_t)
        # Per-residue e-process: log((1/4) sum_c E^(r,c)), then arithmetic mean across h residues.
        log_e_res = jax.scipy.special.logsumexp(log_e_comp, axis=-1) - log_four
        log_e_t = jax.scipy.special.logsumexp(log_e_res, axis=0) - log_lag
        return (log_e_comp, sum_g, sum_g2), jnp.exp(log_e_t)

    init_zeros = jnp.zeros((lag, 4), dtype=dtype)
    _, raw_e = lax.scan(_scan_step, (init_zeros, init_zeros, init_zeros), (signals, residues))
    raw_max = lax.cummax(raw_e, axis=0)

    valid = ~invalid
    e_values = nan_when_false(valid, raw_e)
    running_max = nan_when_false(valid, raw_max)
    rejected = jnp.where(valid, raw_max >= threshold, jnp.zeros(raw_max.shape, dtype=jnp.bool_))
    return CalibrationEProcessResult(
        e_values=e_values,
        running_max=running_max,
        rejected=rejected,
    )
