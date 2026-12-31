"""Vectorized generalized energy distance (Szekely & Rizzo 2013) for JAX arrays."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from substrax.math import pow2_divisor, working_float_dtype
from substrax.validation import validate_positive_int

from calibrax.metrics._utils import reduce_values
from calibrax.metrics.functional._pairwise import pairwise_norm_power


_BATCHED_SAMPLES_NDIM = 3
_VALID_REDUCTIONS = frozenset({"none", "mean", "sum", "batch_sum"})


def _row_cancelled_term(
    a: jax.Array,
    b: jax.Array,
    *,
    beta: float,
    chunk_size: int | None,
) -> jax.Array:
    """Compute ``mean_i (mean_j ||a_i - b_j||^beta - mean_{i'} ||a_i - a_{i'}||^beta)``."""
    if chunk_size is None:
        d_ab = pairwise_norm_power(a, b, beta=beta)
        d_aa = pairwise_norm_power(a, a, beta=beta)
        return jnp.mean(jnp.mean(d_ab, axis=-1) - jnp.mean(d_aa, axis=-1), axis=-1)

    dtype = a.dtype
    n_a, dim = a.shape[-2], a.shape[-1]
    chunk = min(chunk_size, n_a)
    n_chunks = math.ceil(n_a / chunk)
    pad = n_chunks * chunk - n_a
    if pad > 0:
        a_pad = jnp.concatenate([a, jnp.zeros((pad, dim), dtype=dtype)], axis=0)
        valid_mask = jnp.concatenate(
            [jnp.ones((n_a,), dtype=dtype), jnp.zeros((pad,), dtype=dtype)], axis=0
        )
    else:
        a_pad = a
        valid_mask = jnp.ones((n_a,), dtype=dtype)

    blocks = a_pad.reshape((n_chunks, chunk, dim))
    mask_blocks = valid_mask.reshape((n_chunks, chunk))

    @jax.checkpoint
    def _accum_block(
        total: jax.Array, block_and_mask: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, None]:
        blk, blk_mask = block_and_mask
        row_diff = jnp.mean(pairwise_norm_power(blk, b, beta=beta), axis=-1) - jnp.mean(
            pairwise_norm_power(blk, a, beta=beta), axis=-1
        )
        return total + jnp.sum(row_diff * blk_mask), None

    total_sum, _ = jax.lax.scan(_accum_block, jnp.zeros((), dtype=dtype), (blocks, mask_blocks))
    return total_sum / jnp.asarray(float(n_a), dtype=dtype)


def _energy_distance_pair(
    x: jax.Array,
    y: jax.Array,
    *,
    beta: float,
    chunk_size: int | None,
) -> jax.Array:
    """Scale-safe generalized energy distance V-statistic for a single 2D pair ``(n, d)``."""
    dtype = x.dtype
    max_mag = jnp.maximum(jnp.max(jnp.abs(x)), jnp.max(jnp.abs(y)))
    scale = pow2_divisor(max_mag)
    x_s = x / scale
    y_s = y / scale
    if chunk_size is None:
        # Cancel per-sample baseline distances before averaging over samples to avoid
        # subtracting two large O(n * m) sums in float32.
        d_xy = pairwise_norm_power(x_s, y_s, beta=beta)
        d_xx = pairwise_norm_power(x_s, x_s, beta=beta)
        d_yy = pairwise_norm_power(y_s, y_s, beta=beta)
        term_x = jnp.mean(jnp.mean(d_xy, axis=-1) - jnp.mean(d_xx, axis=-1), axis=-1)
        term_y = jnp.mean(jnp.mean(d_xy, axis=-2) - jnp.mean(d_yy, axis=-1), axis=-1)
        energy_scaled = term_x + term_y
    else:
        energy_scaled = _row_cancelled_term(
            x_s, y_s, beta=beta, chunk_size=chunk_size
        ) + _row_cancelled_term(y_s, x_s, beta=beta, chunk_size=chunk_size)
    if beta == 1.0:
        return energy_scaled * scale
    if beta == 2.0:  # noqa: PLR2004
        return energy_scaled * (scale * scale)
    return energy_scaled * jnp.power(scale, jnp.asarray(beta, dtype=dtype))


def _validate_energy_distance_args(
    *,
    beta: float,
    chunk_size: int | None,
    reduction: str,
) -> int | None:
    """Validate scalar hyperparameters of :func:`energy_distance`."""
    if isinstance(beta, bool) or not (math.isfinite(beta) and 0.0 < beta <= 2.0):  # noqa: PLR2004
        msg = f"energy_distance requires finite beta in (0, 2], got {beta!r}"
        raise ValueError(msg)
    validated_chunk_size = (
        None if chunk_size is None else validate_positive_int(chunk_size, "chunk_size")
    )
    if reduction not in _VALID_REDUCTIONS:
        msg = f"Unknown reduction {reduction!r}; expected one of {sorted(_VALID_REDUCTIONS)}"
        raise ValueError(msg)
    return validated_chunk_size


def energy_distance(
    x: ArrayLike,
    y: ArrayLike,
    *,
    beta: float = 1.0,
    chunk_size: int | None = None,
    reduction: str = "mean",
    weights: ArrayLike | None = None,
) -> jax.Array:
    """Generalized energy distance V-statistic between empirical samples (Szekely & Rizzo 2013).

    Computes the empirical V-statistic
    ``E_beta(X, Y) = 2 * mean_{i,j} ||x_i - y_j||_2^beta - mean_{i,i'} ||x_i - x_{i'}||_2^beta
    - mean_{j,j'} ||y_j - y_{j'}||_2^beta`` for ``0 < beta <= 2``. Note that
    ``scipy.stats.energy_distance`` returns ``sqrt(E_1)`` (the metric square root), whereas
    this function returns ``E_beta`` directly.

    Peak memory is ``O(n * m * d)`` when ``chunk_size=None``; pass a positive
    ``chunk_size`` to tile pairwise reductions with ``jax.lax.scan`` and ``@jax.checkpoint``
    in ``O(chunk_size * max(n, m) * d)`` memory. Accepts 1D ``(n,)``, 2D ``(n, d)``, or
    batched 3D ``(batch, n, d)`` sample arrays.

    Note:
        Direction: LOWER (0.0 = identical distributions).
        Range: ``[0, inf)``.
        Symmetric. Squared metric (``sqrt(E_beta)`` satisfies the triangle inequality for
        ``0 < beta < 2``; reduces to ``2 * ||E[X] - E[Y]||_2^2`` at ``beta = 2``).

    Args:
        x: First sample array of shape ``(n,)``, ``(n, d)``, or ``(batch, n, d)``.
        y: Second sample array with matching rank and feature dimension (and matching batch
            size when 3D).
        beta: Power exponent in ``(0, 2]`` (default ``1.0``).
        chunk_size: Optional positive block size for tiled pairwise reduction. ``None``
            computes the full pairwise tensor.
        reduction: Reduction over the batch axis for 3D inputs (``"none"``, ``"mean"``,
            ``"sum"``, ``"batch_sum"``). Validated on all input ranks.
        weights: Optional per-batch weights for 3D inputs; rejected on 1D/2D inputs.

    Returns:
        Scalar energy distance V-statistic (or per-batch vector when 3D with
        ``reduction="none"``).

    Raises:
        ValueError: If ``beta`` is outside ``(0, 2]``, ``chunk_size`` is not a positive
            integer, ``reduction`` is invalid, ``weights`` is passed for 1D/2D inputs,
            input ranks exceed 3 or differ, feature or batch dimensions mismatch, or
            either sample set is empty.
    """
    valid_chunk_size = _validate_energy_distance_args(
        beta=beta, chunk_size=chunk_size, reduction=reduction
    )
    x_raw = jnp.asarray(x)
    y_raw = jnp.asarray(y)
    dtype = working_float_dtype(x_raw, y_raw)
    x_arr = x_raw.astype(dtype)
    y_arr = y_raw.astype(dtype)
    if x_arr.ndim != y_arr.ndim or x_arr.ndim not in {1, 2, _BATCHED_SAMPLES_NDIM}:
        msg = (
            "energy_distance requires matching 1D, 2D, or 3D arrays; "
            f"got {x_arr.shape} and {y_arr.shape}"
        )
        raise ValueError(msg)
    if x_arr.ndim < _BATCHED_SAMPLES_NDIM and weights is not None:
        msg = "weights is only supported for batched 3D inputs in energy_distance"
        raise ValueError(msg)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]
        y_arr = y_arr[:, None]
    if x_arr.shape[-1] != y_arr.shape[-1]:
        msg = f"Feature dimension mismatch: {x_arr.shape[-1]} vs {y_arr.shape[-1]}"
        raise ValueError(msg)
    if x_arr.shape[-2] == 0 or y_arr.shape[-2] == 0:
        msg = "energy_distance requires at least one sample in x and y"
        raise ValueError(msg)
    if x_arr.ndim == _BATCHED_SAMPLES_NDIM:
        if x_arr.shape[0] != y_arr.shape[0]:
            msg = f"Batch size mismatch: {x_arr.shape[0]} vs {y_arr.shape[0]}"
            raise ValueError(msg)
        batch_vals = jax.vmap(
            lambda a, b: _energy_distance_pair(a, b, beta=beta, chunk_size=valid_chunk_size)
        )(x_arr, y_arr)
        return reduce_values(batch_vals, weights=weights, reduction=reduction)
    return _energy_distance_pair(x_arr, y_arr, beta=beta, chunk_size=valid_chunk_size)


__all__ = ["energy_distance"]
