"""The percentile bootstrap confidence interval of a statistic.

Resampling with replacement, the statistic on each resample, and the interval between the
``(1 - confidence) / 2`` and ``(1 + confidence) / 2`` quantiles of those values (the percentile
interval, Efron and Tibshirani 1993; ``scipy.stats.bootstrap(method="percentile")``). Several
arrays are resampled together, with the same indices along their first axis, as scipy's
``paired=True``. By default every resample is evaluated in one ``jax.vmap``, so the statistic
runs once as a batched computation instead of once per resample, and the whole function traces
under ``jax.jit``.

**The default's memory is linear in ``num_resamples``; with ``batch_size`` it does not depend on
it.** Each resample draws its own indices from its own key, ``jax.random.split`` and then an
int32 ``jax.random.randint`` inside the mapped function, as jaxgsa's ``resample_keys`` and
``draw_rows`` do, so no ``num_resamples`` by length index array ever exists. With
``batch_size=None`` one ``vmap`` holds every resample's indices, gathers and workspace at once:
XLA's compiled memory analysis of a Spearman correlation over 2,778,200 rows gives 16.1 GB of
temporaries at 100 resamples and 161 GB at 1,000. With ``batch_size`` only one group is live:
1.64 GB at ``batch_size=10`` for the same statistic and rows, at 100, 1,000 or 10,000
resamples. This is the trade scipy's ``bootstrap(batch=...)`` documents as ``O(batch * n)``.
Larger groups run faster: on CPU, at 100 resamples over those rows, ``batch_size=50`` took about
26 s, 10 about 32 s, and 1 about 137 s.

**Grouping is not bit-identical to the default, and the difference is a few ULP.** Each
resample's indices are the same at every batch size, and its *mathematical* value is
independent of the grouping, but XLA's reduction layout is not: a statistic containing
floating-point reductions over the data axis accumulates in an order that depends on the batch
shape. Measured with float32 data at 32 resamples over 400 to 50,000 rows, on CPU and on an RTX
4090, a mean moved at most 1.6 ULP and a mean-centred dot product at most 3 ULP. So a caller
who has pinned figures to the last bit must re-measure rather than assume. A ``batch_size``
above ``num_resamples`` was exact on both backends, because it leaves a single group and no
scan, which also means it saves no memory.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
from jax.scipy.special import ndtr, ndtri
from jax.typing import ArrayLike
from substrax.control_flow import check_batch_size
from substrax.rng import require_key
from substrax.solver import nan_when_false
from substrax.validation import validate_positive_int


DEFAULT_RESAMPLES = 1000
_MIN_BCA_LENGTH = 2
# numpy's interpolation measures from the nearer neighbour: below this fraction from the lower.
_NEARER_LOWER = 0.5


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class BootstrapInterval:
    """A statistic's value on the data and its bootstrap confidence interval.

    Attributes:
        value: The statistic on the full data.
        lower: The interval's lower bound.
        upper: The interval's upper bound.
        samples: The statistic on each resample, shape ``(num_resamples,)``.
        bias_correction: BCa bias-correction parameter ``z0`` when ``method="bca"``, else ``None``.
        acceleration: BCa jackknife acceleration ``a`` when ``method="bca"``, else ``None``.
        bca_valid: Scalar boolean validity flag for BCa parameters when ``method="bca"``,
            else ``None``.
    """

    value: jax.Array
    lower: jax.Array
    upper: jax.Array
    samples: jax.Array
    bias_correction: jax.Array | None = None
    acceleration: jax.Array | None = None
    bca_valid: jax.Array | None = None


def check_confidence(confidence: float) -> None:
    """Refuse a confidence level outside ``(0, 1)``.

    Args:
        confidence: The interval's confidence level.

    Raises:
        ValueError: If ``confidence`` is outside ``(0, 1)``.
    """
    if not 0.0 < confidence < 1.0:
        msg = f"confidence must lie in (0, 1), got {confidence}"
        raise ValueError(msg)


# Minimum floating bit width for quantile index arithmetic and BCa ndtri.
_MIN_WORK_FLOAT_BITS = 32


def _bootstrap_work_dtype(dtype: jnp.dtype) -> jnp.dtype:
    """Resolve floating working dtype without implicit mixed int/float promotion.

    Promotes sub-32-bit floating dtypes (``float16`` / ``bfloat16``) to ``float32``
    so quantile index arithmetic (``q * (n - 1)``) and ``ndtri`` never overflow or
    lose integer precision for large resample counts.
    """
    if jnp.issubdtype(dtype, jnp.floating) and jnp.finfo(dtype).bits >= _MIN_WORK_FLOAT_BITS:
        return jnp.dtype(dtype)
    if dtype in (jnp.int64, jnp.uint64) and jax.config.jax_enable_x64:
        return jnp.dtype(jnp.float64)
    return jnp.dtype(jnp.float32)


def _percentile_traced(ordered: jax.Array, q: float | jax.Array) -> jax.Array:
    """JAX-traced linear quantile interpolation matching NumPy's ``_lerp`` rule.

    Casts ``ordered`` and ``q`` to a common floating working dtype so ``int32``
    and ``float64`` statistics trace cleanly under ``jax.numpy_dtype_promotion("strict")``
    while staying exact when both neighbours are equal.
    """
    work_dtype = _bootstrap_work_dtype(ordered.dtype)
    ordered_w = ordered.astype(work_dtype)
    q_w = jnp.asarray(q, dtype=work_dtype)
    last = ordered_w.shape[0] - 1
    safe_q = jnp.clip(q_w, jnp.asarray(0.0, dtype=work_dtype), jnp.asarray(1.0, dtype=work_dtype))
    position = safe_q * jnp.asarray(float(last), dtype=work_dtype)
    below_f = jnp.floor(position)
    below = below_f.astype(jnp.int32)
    above = jnp.minimum(below + jnp.int32(1), jnp.int32(last))
    fraction = position - below_f
    low, high = ordered_w[below], ordered_w[above]
    step = high - low
    half = jnp.asarray(_NEARER_LOWER, dtype=work_dtype)
    one = jnp.asarray(1.0, dtype=work_dtype)
    return jnp.where(fraction < half, low + step * fraction, high - step * (one - fraction))


def _bca_parameters(
    value: jax.Array,
    samples: jax.Array,
    arrays: list[jax.Array],
    statistic: Callable[..., ArrayLike],
    *,
    batch_size: int | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute BCa bias-correction ``z0``, jackknife acceleration ``a``, and validity flag."""
    work_dtype = _bootstrap_work_dtype(samples.dtype)
    samples_f = samples.astype(work_dtype)
    val_f = value.astype(work_dtype)

    b_count = samples_f.shape[0]
    lower_nonzeros = jnp.count_nonzero(samples_f < val_f) + jnp.count_nonzero(samples_f <= val_f)
    upper_nonzeros = (2 * b_count) - lower_nonzeros
    tail_nonzeros = jnp.minimum(lower_nonzeros, upper_nonzeros)
    valid_pct = tail_nonzeros > 0
    tail_pct = tail_nonzeros.astype(work_dtype) / jnp.asarray(2.0 * b_count, dtype=work_dtype)
    abs_z0 = -ndtri(jnp.where(valid_pct, tail_pct, jnp.asarray(0.5, dtype=work_dtype)))
    z0_hat = jnp.where(lower_nonzeros <= upper_nonzeros, -abs_z0, abs_z0)

    length = arrays[0].shape[0]
    base = jnp.arange(length - 1, dtype=jnp.int32)

    def one_jackknife(drop_idx: jax.Array) -> jax.Array:
        keep_idx = jnp.where(base < drop_idx, base, base + 1)
        return jnp.asarray(statistic(*(a[keep_idx] for a in arrays)))

    drop_indices = jnp.arange(length, dtype=jnp.int32)
    theta_jack = (
        jax.vmap(one_jackknife)(drop_indices)
        if batch_size is None
        else jax.lax.map(one_jackknife, drop_indices, batch_size=batch_size)
    ).astype(work_dtype)

    u = jnp.asarray(float(length - 1), dtype=work_dtype) * (jnp.mean(theta_jack) - theta_jack)
    u_sq_sum = jnp.sum(u * u)
    valid_jack = u_sq_sum > 0.0
    one = jnp.asarray(1.0, dtype=work_dtype)
    safe_u_sq = jnp.where(valid_jack, u_sq_sum, one)
    a_hat = jnp.sum(u * u * u) / (
        jnp.asarray(6.0, dtype=work_dtype) * safe_u_sq * jnp.sqrt(safe_u_sq)
    )
    valid_params = valid_pct & valid_jack & (~jnp.isnan(val_f)) & (~jnp.any(jnp.isnan(samples_f)))
    return z0_hat, a_hat, valid_params


def _bca_bounds(
    ordered: jax.Array,
    *,
    z0_hat: jax.Array,
    a_hat: jax.Array,
    valid_params: jax.Array,
    confidence: float,
) -> tuple[jax.Array, jax.Array]:
    """Bias-corrected and accelerated (BCa) bounds (Efron 1987; SciPy ``_bca_interval``)."""
    work_dtype = _bootstrap_work_dtype(ordered.dtype)
    ordered_f = ordered.astype(work_dtype)

    one = jnp.asarray(1.0, dtype=work_dtype)
    tail = (1.0 - confidence) / 2.0
    z_alpha = ndtri(jnp.asarray(tail, dtype=work_dtype))
    num1 = z0_hat + z_alpha
    num2 = z0_hat - z_alpha
    denom1 = one - a_hat * num1
    denom2 = one - a_hat * num2
    valid = valid_params & (denom1 > 0.0) & (denom2 > 0.0)
    alpha_1 = ndtr(z0_hat + num1 / jnp.where(denom1 > 0.0, denom1, one))
    alpha_2 = ndtr(z0_hat + num2 / jnp.where(denom2 > 0.0, denom2, one))
    return (
        nan_when_false(valid, _percentile_traced(ordered_f, alpha_1)),
        nan_when_false(valid, _percentile_traced(ordered_f, alpha_2)),
    )


def _invert_bca_p_values(
    samples: jax.Array,
    null_value: jax.Array,
    *,
    z0_hat: jax.Array,
    a_hat: jax.Array,
    valid_params: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Invert Efron's BCa bounds directly for both one-sided tails without ``1 - p`` cancellation."""
    work_dtype = z0_hat.dtype
    samples_f = samples.astype(work_dtype)
    null_f = null_value.astype(work_dtype)
    b_count = samples_f.shape[0]

    # Mid-CDF folded onto (0, 0.5] so ndtri avoids 1 - eps cancellation at the upper tail.
    expanded_null = null_f[..., None]
    below = jnp.sum(samples_f < expanded_null, axis=-1)
    at_or_below = jnp.sum(samples_f <= expanded_null, axis=-1)
    lower_num = below + at_or_below + 1
    upper_num = (2 * b_count + 2) - lower_num
    q_tail = jnp.minimum(lower_num, upper_num).astype(work_dtype) / jnp.asarray(
        2.0 * (b_count + 1), dtype=work_dtype
    )
    abs_w = -ndtri(q_tail)
    w = jnp.where(lower_num <= upper_num, -abs_w, abs_w)
    delta = w - z0_hat
    one = jnp.asarray(1.0, dtype=work_dtype)
    zero = jnp.asarray(0.0, dtype=work_dtype)
    denom = one + a_hat * delta
    z_alpha = delta / jnp.where(denom > 0.0, denom, one) - z0_hat
    p_greater = jnp.where(denom > 0.0, ndtr(z_alpha), jnp.where(delta < 0.0, zero, one))
    p_less = jnp.where(denom > 0.0, ndtr(-z_alpha), jnp.where(delta < 0.0, one, zero))
    valid = valid_params & (~jnp.isnan(null_f))
    return p_greater, p_less, valid


def _draw_bootstrap_indices(
    draw_key: jax.Array,
    length: int,
    *,
    block_length: int,
    block_method: Literal["moving", "circular"],
) -> jax.Array:
    """Draw ``length`` int32 resampling indices for i.i.d. or contiguous block bootstrap."""
    if block_length == 1:
        return jax.random.randint(draw_key, (length,), 0, length, dtype=jnp.int32)
    num_blocks = (length + block_length - 1) // block_length
    max_start = length if block_method == "circular" else length - block_length + 1
    starts = jax.random.randint(draw_key, (num_blocks,), 0, max_start, dtype=jnp.int32)
    offsets = jnp.arange(block_length, dtype=jnp.int32)
    indices = (starts[:, None] + offsets[None, :]).reshape(-1)[:length]
    if block_method == "circular":
        return indices % length
    return indices


def _validate_block_options(
    length: int,
    *,
    method: str,
    block_length: int,
    block_method: str,
) -> int:
    """Validate block-bootstrap parameters against sample length and interval method."""
    if block_method not in ("moving", "circular"):
        msg = f"block_method must be 'moving' or 'circular', got {block_method!r}"
        raise ValueError(msg)
    validated_block_length = validate_positive_int(block_length, "block_length")
    if validated_block_length > length:
        msg = f"block_length ({validated_block_length}) must not exceed array length ({length})"
        raise ValueError(msg)
    if method == "bca" and validated_block_length > 1:
        msg = "method='bca' uses i.i.d. leave-one-out jackknife and requires block_length=1"
        raise ValueError(msg)
    return validated_block_length


def _validate_bootstrap_args(
    data: tuple[ArrayLike, ...],
    *,
    num_resamples: int,
    confidence: float,
    batch_size: int | None,
    method: str,
    block_length: int,
    block_method: str,
) -> tuple[list[jax.Array], int, int | None, int]:
    """Validate bootstrap arguments and return converted arrays and plain integer counts."""
    if not data:
        msg = "bootstrap_interval needs at least one array to resample"
        raise ValueError(msg)
    validated_num_resamples = validate_positive_int(num_resamples, "num_resamples")
    validated_batch_size = check_batch_size(batch_size)
    if method not in ("percentile", "bca"):
        msg = f"method must be 'percentile' or 'bca', got {method!r}"
        raise ValueError(msg)
    check_confidence(confidence)
    arrays = [jnp.asarray(array) for array in data]
    length = arrays[0].shape[0]
    if any(array.shape[0] != length for array in arrays):
        lengths = [array.shape[0] for array in arrays]
        msg = f"arrays resampled together must have the same length, got {lengths}"
        raise ValueError(msg)
    validated_block_length = _validate_block_options(
        length, method=method, block_length=block_length, block_method=block_method
    )
    if method == "bca" and length < _MIN_BCA_LENGTH:
        msg = f"BCa bootstrap requires at least 2 observations, got {length}"
        raise ValueError(msg)
    return arrays, validated_num_resamples, validated_batch_size, validated_block_length


def _draw_bootstrap_samples(
    statistic: Callable[..., ArrayLike],
    arrays: list[jax.Array],
    *,
    resample_key: jax.Array,
    num_resamples: int,
    batch_size: int | None,
    block_length: int,
    block_method: Literal["moving", "circular"],
) -> tuple[jax.Array, jax.Array]:
    """Evaluate point estimate and ``num_resamples`` bootstrap draws."""
    length = arrays[0].shape[0]
    value = jnp.asarray(statistic(*arrays))
    # One key per resample, and each resample draws its own indices inside the mapped function,
    # as jaxgsa's `resample_keys` and `draw_rows` do: no `(num_resamples, length)` index array
    # exists, so a group's draw is all that is live, and a resample's indices depend only on its
    # key, never on the grouping. int32, so x64 neither doubles the draw nor changes its stream.
    resample_keys = jax.random.split(resample_key, num_resamples)

    def one_resample(draw_key: jax.Array) -> jax.Array:
        index = _draw_bootstrap_indices(
            draw_key, length, block_length=block_length, block_method=block_method
        )
        return jnp.asarray(statistic(*(a[index] for a in arrays)))

    # `batch_size=None` evaluates every resample in one `jax.vmap`. With a batch size,
    # `jax.lax.map` vmaps one group at a time, so a reduction inside the statistic accumulates
    # over a group instead of over every resample (differing by a few ULP when
    # `batch_size < num_resamples`), without a `jax.checkpoint` boundary (bootstrap resampling
    # is forward-only and preserves bitwise equality when `batch_size >= num_resamples`).
    if batch_size is None:
        samples = jax.vmap(one_resample)(resample_keys)
    else:
        samples = jax.lax.map(one_resample, resample_keys, batch_size=batch_size)
    return value, samples


def _select_p_value_tail(
    p_greater: jax.Array,
    p_less: jax.Array,
    valid: jax.Array,
    *,
    alternative: Literal["two-sided", "greater", "less"],
    work_dtype: jnp.dtype,
) -> jax.Array:
    """Select one-sided or two-sided p-value and mask invalid entries cleanly."""
    if alternative == "greater":
        raw_p = p_greater
    elif alternative == "less":
        raw_p = p_less
    else:
        raw_p = jnp.minimum(
            jnp.asarray(2.0, dtype=work_dtype) * jnp.minimum(p_greater, p_less),
            jnp.asarray(1.0, dtype=work_dtype),
        )
    return nan_when_false(valid, raw_p)


def _resolve_interval_bca_params(
    interval: BootstrapInterval,
    *,
    method: Literal["auto", "percentile", "bca"],
) -> tuple[jax.Array, jax.Array, jax.Array] | None:
    """Validate and resolve BCa parameters stored on a ``BootstrapInterval``."""
    bca_fields = (interval.bias_correction, interval.acceleration, interval.bca_valid)
    present_count = sum(field is not None for field in bca_fields)
    if 0 < present_count < len(bca_fields):
        msg = (
            "BootstrapInterval has partial BCa parameters; bias_correction, "
            "acceleration, and bca_valid must either all be set or all be None"
        )
        raise ValueError(msg)
    if method == "bca":
        if present_count == 0:
            msg = (
                "method='bca' requires a BootstrapInterval computed with method='bca' "
                "(missing bias_correction, acceleration, and bca_valid)"
            )
            raise ValueError(msg)
        return (
            interval.bias_correction,  # type: ignore[return-value]
            interval.acceleration,  # type: ignore[return-value]
            interval.bca_valid,  # type: ignore[return-value]
        )
    if method == "percentile" or present_count == 0:
        return None
    return (
        interval.bias_correction,  # type: ignore[return-value]
        interval.acceleration,  # type: ignore[return-value]
        interval.bca_valid,  # type: ignore[return-value]
    )


def bootstrap_interval(  # noqa: DOC502  # validated in helper
    statistic: Callable[..., ArrayLike],
    *data: ArrayLike,
    key: jax.Array,
    num_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = 0.95,
    batch_size: int | None = None,
    method: Literal["percentile", "bca"] = "percentile",
    block_length: int = 1,
    block_method: Literal["moving", "circular"] = "circular",
) -> BootstrapInterval:
    """The percentile or BCa bootstrap confidence interval of ``statistic`` over ``data``.

    With ``block_length=1`` (default), performs standard i.i.d. resampling with
    replacement. With ``block_length > 1``, performs contiguous block resampling for
    serially dependent time series using either circular wrap-around blocks
    (``block_method="circular"``, Politis and Romano 1992 — equal marginal selection
    probability per observation) or non-wrapping moving blocks
    (``block_method="moving"``, Kuensch 1989), while preserving ``jax.lax.map``
    ``O(batch_size * n)`` memory control and ``jax.jit`` compatibility.

    Args:
        statistic: A function of the arrays in ``data`` returning a scalar; it must trace under
            ``jax.vmap``.
        *data: Arrays resampled together along their first axis.
        key: Single JAX PRNG key split into one key per resample.
        num_resamples: Number of bootstrap resamples.
        confidence: Confidence level of the interval, in ``(0, 1)``.
        batch_size: Resamples evaluated together. ``None`` evaluates all of them in one
            ``jax.vmap``, holding every resample's indices and intermediates at once, so its
            memory grows with ``num_resamples`` (and as ``O(n^2)`` during the ``n`` leave-one-out
            jackknife evaluations when ``method="bca"``). An integer groups both bootstrap
            resamples and BCa leave-one-out jackknife passes through ``jax.lax.map``: memory then
            scales as ``O(batch_size * n)`` regardless of ``num_resamples`` or ``n``. Give one
            when ``num_resamples`` times the data's length (or ``n^2`` under ``method="bca"``) is
            large. Every batch size draws the same resamples; the grouping can move a reduction's
            last bits by a few ULP (the module docstring carries the measurements), so re-measure
            before adopting it under figures pinned exactly.
        method: Interval construction method: ``"percentile"`` (default) or ``"bca"``
            (Efron's bias-corrected and accelerated interval using leave-one-out jackknife
            acceleration, matching ``scipy.stats.bootstrap(..., method="BCa")``). Requires
            ``block_length=1``.
        block_length: Contiguous block length for time-series resampling (``1 <= block_length
            <= n``; default ``1`` for i.i.d. bootstrap).
        block_method: Block boundary convention when ``block_length > 1``: ``"circular"``
            (default, wraps modulo ``n`` per Politis & Romano 1992) or ``"moving"``
            (overlapping blocks in ``[0, n - block_length]`` per Kuensch 1989).

    Returns:
        The statistic's value, the interval and the resampled values.

    Raises:
        ValueError: If no array is given, the arrays differ in length, ``num_resamples`` is below
            one, ``batch_size`` is given and below one, ``confidence`` is outside ``(0, 1)``,
            ``method`` or ``block_method`` is unsupported, ``block_length`` is outside
            ``[1, length]``, or ``method="bca"`` is requested with ``block_length > 1`` or fewer
            than two observations.
    """
    resample_key = require_key(key, name="key")
    arrays, valid_num_resamples, valid_batch_size, valid_block_length = _validate_bootstrap_args(
        data,
        num_resamples=num_resamples,
        confidence=confidence,
        batch_size=batch_size,
        method=method,
        block_length=block_length,
        block_method=block_method,
    )
    value, samples = _draw_bootstrap_samples(
        statistic,
        arrays,
        resample_key=resample_key,
        num_resamples=valid_num_resamples,
        batch_size=valid_batch_size,
        block_length=valid_block_length,
        block_method=block_method,
    )
    ordered = jnp.sort(samples)
    bias_correction: jax.Array | None = None
    acceleration: jax.Array | None = None
    bca_valid: jax.Array | None = None
    if method == "bca":
        bias_correction, acceleration, bca_valid = _bca_parameters(
            value, samples, arrays, statistic, batch_size=valid_batch_size
        )
        lower, upper = _bca_bounds(
            ordered,
            z0_hat=bias_correction,
            a_hat=acceleration,
            valid_params=bca_valid,
            confidence=confidence,
        )
    else:
        tail = (1.0 - confidence) / 2.0
        lower = _percentile_traced(ordered, tail)
        upper = _percentile_traced(ordered, 1.0 - tail)
    return BootstrapInterval(
        value=value,
        lower=lower,
        upper=upper,
        samples=samples,
        bias_correction=bias_correction,
        acceleration=acceleration,
        bca_valid=bca_valid,
    )


def bootstrap_p_value_from_interval(  # noqa: DOC502  # BCa validation in helper
    interval: BootstrapInterval,
    *,
    null_value: ArrayLike = 0.0,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    method: Literal["auto", "percentile", "bca"] = "auto",
) -> jax.Array:
    """Compute a bootstrap p-value by reusing a precomputed :class:`BootstrapInterval`.

    Reuses ``interval.samples`` (and, for BCa intervals, ``interval.bias_correction``,
    ``interval.acceleration``, and ``interval.bca_valid``) without repeating bootstrap
    resampling or leave-one-out jackknife passes. Calling this with multiple
    ``null_value`` / ``alternative`` pairs (such as non-inferiority and regression gates)
    shares one bootstrap pass and matches :func:`bootstrap_p_value` to the last bit.

    Args:
        interval: A :class:`BootstrapInterval` returned by :func:`bootstrap_interval`.
        null_value: Null hypothesis threshold(s) ``theta_0`` (scalar or array).
        alternative: Alternative hypothesis: ``"greater"`` tests ``H0: theta <= null_value``,
            ``"less"`` tests ``H0: theta >= null_value``, and ``"two-sided"`` tests
            ``H0: theta == null_value``.
        method: Inversion family: ``"auto"`` (default, uses BCa when ``interval`` carries
            BCa parameters and percentile otherwise), ``"percentile"``, or ``"bca"``.

    Returns:
        Scalar or array p-value(s) matching the shape of ``null_value``.

    Raises:
        ValueError: If ``alternative`` or ``method`` is unsupported, ``interval.samples`` is
            not a non-empty 1-D array, ``interval`` has partial BCa parameters, or
            ``method="bca"`` is requested on an interval without BCa parameters.
    """
    if alternative not in ("two-sided", "greater", "less"):
        msg = f"alternative must be 'two-sided', 'greater', or 'less', got {alternative!r}"
        raise ValueError(msg)
    if method not in ("auto", "percentile", "bca"):
        msg = f"method must be 'auto', 'percentile', or 'bca', got {method!r}"
        raise ValueError(msg)
    samples = jnp.asarray(interval.samples)
    if samples.ndim != 1 or samples.shape[0] < 1:
        msg = f"interval.samples must be a non-empty 1-D array, got shape {samples.shape}"
        raise ValueError(msg)

    bca_params = _resolve_interval_bca_params(interval, method=method)
    null_arr = jnp.asarray(null_value)
    work_dtype = _bootstrap_work_dtype(samples.dtype)

    if bca_params is not None:
        z0_hat, a_hat, valid_params = bca_params
        p_greater, p_less, valid = _invert_bca_p_values(
            samples, null_arr, z0_hat=z0_hat, a_hat=a_hat, valid_params=valid_params
        )
        return _select_p_value_tail(
            p_greater, p_less, valid, alternative=alternative, work_dtype=z0_hat.dtype
        )

    samples_f = samples.astype(work_dtype)
    null_f = null_arr.astype(work_dtype)
    expanded_null = null_f[..., None]
    denom = jnp.asarray(float(samples.shape[0] + 1), dtype=work_dtype)
    p_greater = (jnp.sum(samples_f <= expanded_null, axis=-1) + 1).astype(work_dtype) / denom
    p_less = (jnp.sum(samples_f >= expanded_null, axis=-1) + 1).astype(work_dtype) / denom
    valid = (~jnp.any(jnp.isnan(samples_f))) & (~jnp.isnan(null_f))
    return _select_p_value_tail(
        p_greater, p_less, valid, alternative=alternative, work_dtype=work_dtype
    )


# PLR0913: mirrors bootstrap_interval's resampling knobs plus null_value and alternative.
def bootstrap_p_value(  # noqa: DOC502, PLR0913  # validated in helper
    statistic: Callable[..., ArrayLike],
    *data: ArrayLike,
    null_value: ArrayLike = 0.0,
    key: jax.Array,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    num_resamples: int = DEFAULT_RESAMPLES,
    batch_size: int | None = None,
    method: Literal["percentile", "bca"] = "percentile",
    block_length: int = 1,
    block_method: Literal["moving", "circular"] = "circular",
) -> jax.Array:
    """Compute a bootstrap p-value by inverting the percentile or BCa confidence interval.

    Under ``method="bca"``, inverts Efron's bias-corrected and accelerated confidence bound
    (Efron 1987; DiCiccio & Efron 1996) so that ``p_value < alpha`` agrees with the BCa
    confidence interval excluding ``null_value`` at level ``1 - alpha`` (one-sided) or
    ``1 - 2 * alpha`` (two-sided). Accepts scalar or array ``null_value`` so multiple
    thresholds (for example a non-inferiority margin and zero) share one bootstrap and
    jackknife pass.

    Args:
        statistic: Pure JAX function mapping the resampled arrays to a scalar.
        *data: One or more arrays of the same leading length, resampled together.
        null_value: Null hypothesis threshold(s) ``theta_0`` (scalar or array).
        key: Single JAX PRNG key split into one key per resample.
        alternative: Alternative hypothesis: ``"greater"`` tests ``H0: theta <= null_value``,
            ``"less"`` tests ``H0: theta >= null_value``, and ``"two-sided"`` tests
            ``H0: theta == null_value``.
        num_resamples: Number of bootstrap resamples.
        batch_size: Optional ``jax.lax.map`` chunk size bounding peak memory.
        method: Confidence-interval family to invert: ``"percentile"`` or ``"bca"``.
        block_length: Contiguous block length for time-series resampling (``1`` for i.i.d.).
        block_method: Block boundary convention when ``block_length > 1``.

    Returns:
        Scalar or array p-value(s) matching the shape of ``null_value``.

    Raises:
        ValueError: If ``alternative`` is unsupported or any bootstrap parameter is invalid.
    """
    if alternative not in ("two-sided", "greater", "less"):
        msg = f"alternative must be 'two-sided', 'greater', or 'less', got {alternative!r}"
        raise ValueError(msg)
    resample_key = require_key(key, name="key")
    arrays, valid_num_resamples, valid_batch_size, valid_block_length = _validate_bootstrap_args(
        data,
        num_resamples=num_resamples,
        confidence=0.95,
        batch_size=batch_size,
        method=method,
        block_length=block_length,
        block_method=block_method,
    )
    value, samples = _draw_bootstrap_samples(
        statistic,
        arrays,
        resample_key=resample_key,
        num_resamples=valid_num_resamples,
        batch_size=valid_batch_size,
        block_length=valid_block_length,
        block_method=block_method,
    )
    bias_correction: jax.Array | None = None
    acceleration: jax.Array | None = None
    bca_valid: jax.Array | None = None
    if method == "bca":
        bias_correction, acceleration, bca_valid = _bca_parameters(
            value, samples, arrays, statistic, batch_size=valid_batch_size
        )
    reusable = BootstrapInterval(
        value=value,
        lower=value,
        upper=value,
        samples=samples,
        bias_correction=bias_correction,
        acceleration=acceleration,
        bca_valid=bca_valid,
    )
    return bootstrap_p_value_from_interval(
        reusable,
        null_value=null_value,
        alternative=alternative,
        method=method,
    )
