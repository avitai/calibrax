"""Shared pairwise distance and power helpers for forecasting and divergence metrics."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from substrax.math import safe_norm, safe_root


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def safe_abs_power(diff: jax.Array, order: float) -> jax.Array:
    """Compute ``|diff|**order`` with finite zero at ``diff == 0`` and near-tie-safe JVP."""
    dtype = diff.dtype
    abs_diff = jnp.abs(diff)
    if order == 0.5:  # noqa: PLR2004  # standard Scheuerer-Hamill square-root variogram order
        return safe_root(abs_diff)
    if order == 1.0:
        return abs_diff
    order_arr = jnp.asarray(order, dtype=dtype)
    if order > 1.0:
        return jnp.power(abs_diff, order_arr)
    # Guard only exact zero (NaN == 0.0 is False, preserving NaN propagation).
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    is_zero = diff == zero
    safe_x = jnp.where(is_zero, one, abs_diff)
    return jnp.where(is_zero, zero, jnp.power(safe_x, order_arr))


@safe_abs_power.defjvp
def _safe_abs_power_jvp(
    order: float,
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Propagate exact primal with near-tie-guarded derivative :func:`safe_abs_power_deriv`."""
    (diff,) = primals
    (t_diff,) = tangents
    return safe_abs_power(diff, order), safe_abs_power_deriv(diff, order) * t_diff


def safe_abs_power_deriv(diff: jax.Array, order: float) -> jax.Array:
    """Compute ``d(|diff|**order)/d(diff)`` with near-tie Hessian floor and ``NaN`` propagation.

    For ``0 < order < 2`` (``order != 1``) on inputs already power-of-two rescaled to
    ``O(1)``, floors ``|diff|`` strictly in the derivative with ``hypot(|diff|, eps)``
    so exact ties and near-tied components never overflow first derivatives or Hessians
    while leaving the primal value unbiased and affecting derivatives away from ties by
    less than ``eps^2``. For ``order == 1.0``, returns ``0`` at ``diff == 0`` and
    ``sign(diff)`` elsewhere.
    """
    dtype = diff.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    is_zero = diff == zero
    if order == 1.0:
        return jnp.where(is_zero, zero, jnp.sign(diff))
    abs_diff = jnp.abs(diff)
    if order < 2.0:  # noqa: PLR2004  # second derivative |x|^(p-2) is singular for p < 2
        eps_floor = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
        safe_abs = jnp.where(is_zero, one, jnp.hypot(abs_diff, eps_floor))
    else:
        safe_abs = jnp.where(is_zero, one, abs_diff)
    order_f = jnp.asarray(order, dtype=dtype)
    exp_f = jnp.asarray(order - 1.0, dtype=dtype)
    deriv = order_f * jnp.sign(diff) * jnp.power(safe_abs, exp_f)
    return jnp.where(is_zero, zero, deriv)


def scaled_lp_norm(
    x: jax.Array,
    *,
    order: float,
    axis: int | tuple[int, ...] | None = None,
    mean: bool = False,
    weights: jax.Array | None = None,
) -> jax.Array:
    """Compute ``(reduce(|x|**order))**(1 / order)`` scaled by exact max magnitude.

    Scales ``x`` by ``stop_gradient(max(|x|))`` before exponentiation (following Julia's
    ``LinearAlgebra.generic_normp``) so the largest base raised to ``order`` equals ``1``
    rather than lying in ``[1, 2)``. This avoids overflow at high ``order`` and gradient
    underflow on tiny inputs while preserving ``NaN``/``inf`` propagation and exact zero
    values and gradients at zero.

    Args:
        x: Floating-point array of values or differences.
        order: Norm order ``>= 1.0``.
        axis: Optional axis or axes to reduce over (``None`` reduces all axes).
        mean: When ``True`` and ``weights`` is ``None``, average powered terms instead of
            summing them.
        weights: Optional broadcastable reduction weights (summed against ``|x / scale|**order``).

    Returns:
        Scaled Lp reduction with ``axis`` removed.
    """
    dtype = x.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    largest = jax.lax.stop_gradient(jnp.max(jnp.abs(x), axis=axis, keepdims=True, initial=zero))
    scale = jnp.where(jnp.isfinite(largest) & (largest > zero), largest, one)
    powered = safe_abs_power(x / scale, order)
    scale_out = jnp.squeeze(scale, axis=axis) if axis is not None else jnp.squeeze(scale)
    if weights is not None:
        reduced = jnp.sum(weights * powered, axis=axis)
    elif mean:
        reduced = jnp.mean(powered, axis=axis)
    else:
        reduced = jnp.sum(powered, axis=axis)
    if order == 1.0:
        return reduced * scale_out
    if order == 2.0:  # noqa: PLR2004
        return safe_root(reduced) * scale_out
    return safe_root(reduced, order=order) * scale_out


def pairwise_norm_power(a: jax.Array, b: jax.Array, *, beta: float = 1.0) -> jax.Array:
    """Compute ``||a_i - b_j||_2**beta`` with finite zero derivative on matching points.

    Args:
        a: Array of shape ``(..., n, d)``.
        b: Array of shape ``(..., m, d)``.
        beta: Power exponent in ``(0, 2]``.

    Returns:
        Pairwise powered Euclidean distances of shape ``(..., n, m)``.
    """
    diff = a[..., :, None, :] - b[..., None, :, :]
    if beta == 1.0:
        return safe_norm(diff, axis=-1)
    sq = jnp.sum(jnp.square(diff), axis=-1)
    if beta == 2.0:  # noqa: PLR2004
        return sq
    dtype = a.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    half_beta = jnp.asarray(0.5 * beta, dtype=dtype)
    pos = sq > zero
    safe_sq = jnp.where(pos, sq, one)
    return jnp.where(pos, jnp.power(safe_sq, half_beta), zero)


def tiled_pairwise_norm_power_row_means(
    a: jax.Array,
    b: jax.Array,
    *,
    beta: float = 1.0,
    chunk_size: int | None = None,
) -> jax.Array:
    """Compute per-row ``mean_j ||a_i - b_j||_2**beta`` with optional tiled ``lax.map``.

    Supports both unbatched 2D arrays ``(n, d)`` / ``(m, d)`` (returning shape ``(n,)``)
    and batched 3D arrays ``(batch, n, d)`` / ``(batch, m, d)`` (returning shape
    ``(batch, n)``). When ``chunk_size`` is set, streams blocks of size ``chunk_size``
    along axis ``-2`` of ``a`` via ``jax.lax.map(..., batch_size=chunk_size)`` with
    ``@jax.checkpoint``, reducing peak memory from ``O(batch * n * m * d)`` to
    ``O(batch * chunk_size * m * d)`` without padding or masking.

    Args:
        a: Left sample array of shape ``(n, d)`` or ``(batch, n, d)``.
        b: Right sample array of shape ``(m, d)`` or ``(batch, m, d)``.
        beta: Power exponent in ``(0, 2]`` (default ``1.0``).
        chunk_size: Optional positive block size along ``a``'s sample axis.

    Returns:
        Per-row mean powered Euclidean distance of shape ``(*batch, n)``.
    """
    if chunk_size is None:
        return jnp.mean(pairwise_norm_power(a, b, beta=beta), axis=-1)

    n_a = a.shape[-2]
    a_rows = jnp.moveaxis(a, -2, 0)  # (n_a, *batch_shape, d)

    @jax.checkpoint
    def _row_mean(row: jax.Array) -> jax.Array:
        return jnp.mean(
            pairwise_norm_power(row[..., None, :], b, beta=beta)[..., 0, :],
            axis=-1,
        )

    row_means = jax.lax.map(_row_mean, a_rows, batch_size=min(chunk_size, n_a))
    return jnp.moveaxis(row_means, 0, -1)


def tiled_pairwise_norm_power_mean(
    a: jax.Array,
    b: jax.Array,
    *,
    beta: float = 1.0,
    chunk_size: int | None = None,
) -> jax.Array:
    """Compute ``mean_{i,j} ||a_i - b_j||_2**beta`` with optional tiled ``lax.map`` reduction.

    Delegates to :func:`tiled_pairwise_norm_power_row_means` and averages across ``a``'s
    sample axis, supporting both unbatched 2D ``(n, d)`` / ``(m, d)`` and batched 3D
    ``(batch, n, d)`` / ``(batch, m, d)`` inputs.

    Args:
        a: Left sample array of shape ``(n, d)`` or ``(batch, n, d)``.
        b: Right sample array of shape ``(m, d)`` or ``(batch, m, d)``.
        beta: Power exponent in ``(0, 2]`` (default ``1.0``).
        chunk_size: Optional positive block size along ``a``'s sample axis.

    Returns:
        Mean pairwise powered Euclidean distance per batch element (or scalar when 2D).
    """
    return jnp.mean(
        tiled_pairwise_norm_power_row_means(a, b, beta=beta, chunk_size=chunk_size),
        axis=-1,
    )


__all__ = [
    "pairwise_norm_power",
    "safe_abs_power",
    "safe_abs_power_deriv",
    "scaled_lp_norm",
    "tiled_pairwise_norm_power_mean",
    "tiled_pairwise_norm_power_row_means",
]
