"""Shared pairwise distance and power helpers for forecasting and divergence metrics."""

from __future__ import annotations

import functools
import math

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


def tiled_pairwise_norm_power_mean(
    a: jax.Array,
    b: jax.Array,
    *,
    beta: float = 1.0,
    chunk_size: int | None = None,
) -> jax.Array:
    """Compute ``mean_{i,j} ||a_i - b_j||_2**beta`` with optional tiled ``lax.scan`` reduction.

    Supports both unbatched 2D arrays ``(n, d)`` / ``(m, d)`` (returning a scalar) and
    batched 3D arrays ``(batch, n, d)`` / ``(batch, m, d)`` (returning shape ``(batch,)``).
    When ``chunk_size`` is set, streams blocks of size ``chunk_size`` along axis ``-2`` of
    ``a`` via ``@jax.checkpoint`` and ``jax.lax.scan``, reducing peak memory from
    ``O(batch * n * m * d)`` to ``O(batch * chunk_size * m * d)``.

    Args:
        a: Left sample array of shape ``(n, d)`` or ``(batch, n, d)``.
        b: Right sample array of shape ``(m, d)`` or ``(batch, m, d)``.
        beta: Power exponent in ``(0, 2]`` (default ``1.0``).
        chunk_size: Optional positive block size along ``a``'s sample axis.

    Returns:
        Mean pairwise powered Euclidean distance per batch element (or scalar when 2D).
    """
    if chunk_size is None:
        return jnp.mean(pairwise_norm_power(a, b, beta=beta), axis=(-2, -1))

    dtype = a.dtype
    batch_shape = a.shape[:-2]
    n_a, dim = a.shape[-2], a.shape[-1]
    n_b = b.shape[-2]
    chunk = min(chunk_size, n_a)
    n_chunks = math.ceil(n_a / chunk)
    padded_n = n_chunks * chunk
    pad = padded_n - n_a
    if pad > 0:
        a_pad = jnp.concatenate([a, jnp.zeros((*batch_shape, pad, dim), dtype=dtype)], axis=-2)
        valid_mask = jnp.concatenate(
            [jnp.ones((n_a,), dtype=dtype), jnp.zeros((pad,), dtype=dtype)], axis=0
        )
    else:
        a_pad = a
        valid_mask = jnp.ones((n_a,), dtype=dtype)

    blocks = a_pad.reshape((*batch_shape, n_chunks, chunk, dim))
    blocks_first = jnp.moveaxis(blocks, -3, 0)  # (n_chunks, *batch_shape, chunk, d)
    mask_blocks = valid_mask.reshape((n_chunks, chunk))
    mask_expand = (None,) * len(batch_shape) + (slice(None), None)

    @jax.checkpoint
    def _accum_block(
        total: jax.Array, block_and_mask: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, None]:
        blk, blk_mask = block_and_mask
        dists = pairwise_norm_power(blk, b, beta=beta)
        block_sum = jnp.sum(dists * blk_mask[mask_expand], axis=(-2, -1))
        return total + block_sum, None

    total_sum, _ = jax.lax.scan(
        _accum_block,
        jnp.zeros(batch_shape, dtype=dtype),
        (blocks_first, mask_blocks),
    )
    denom = jnp.asarray(float(n_a), dtype=dtype) * jnp.asarray(float(n_b), dtype=dtype)
    return total_sum / denom


__all__ = [
    "pairwise_norm_power",
    "safe_abs_power",
    "safe_abs_power_deriv",
    "tiled_pairwise_norm_power_mean",
]
