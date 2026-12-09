"""Shared ensemble CRPS kernel with unconditional power-of-two rescaling and ``O(N * M)`` AD memory.

Houses the per-sample ensemble Continuous Ranked Probability Score shared by
:func:`calibrax.metrics.functional.forecasting.fair_crps` (Ferro 2014 unbiased ``1 / (M (M - 1))``
spread) and :func:`calibrax.metrics.functional.regression.crps` (Gneiting & Raftery 2007 empirical
``1 / M^2`` spread).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from calibrax.metrics._utils import _per_sample_pow2_divisor


@jax.custom_jvp
def _per_sample_crps_scaled(
    pred: jax.Array,
    target: jax.Array,
    inv_divisor: jax.Array,
) -> jax.Array:
    """Fused per-sample CRPS with exact power-of-two rescaling and ``O(N * M)`` reverse-mode memory.

    Divides each sample row unconditionally by its exact normal power-of-two divisor
    :func:`substrax.math.pow2_divisor` (shifting IEEE-754 exponents without mantissa rounding error
    or subnormal reciprocals) and multiplies back after forming
    ``forecast_error - 0.5 * inv_divisor * pairwise_sum``, preventing intermediate pairwise-sum
    overflow up to ``finfo(dtype).max`` and subnormal underflow down to ``finfo(dtype).tiny``.

    Defines an explicit antisymmetric custom JVP on the pairwise spread term,

        ``d/dx_i sum_{j,k} |x_j - x_k| = 2 sum_j sign(x_i - x_j)``

    (identically ``2 * (2 * midrank_i - (M + 1))``, the midrank L-moment identity underlying
    rank-based CRPS estimators; Zamo & Naveau 2018; Jordan, Kruger & Lerch 2019), paired with
    JAX's tie-exact ``abs`` subgradient (``+1`` at ``pred >= target``, ``-1`` at ``pred < target``)
    on ``|pred - target|``. Under reverse-mode differentiation XLA reduces
    ``sign(pred_i - pred_j)`` over the trailing member axis in registers instead of saving an
    ``(n_samples, n_members, n_members)`` pairwise residual tensor or an extra rescaled
    ``(n_samples, n_members)`` copy on the tape. Chosen over member-axis chunked loops and explicit
    ``i < j`` pair loops so both forward and backward passes remain single vectorized XLA
    reductions with ``O(N * M)`` temporary memory and exact pairwise subgradients at ties.

    Args:
        pred: Ensemble predictions of shape ``(n_samples, n_members)`` in working floating dtype.
        target: Observed targets of shape ``(n_samples,)`` in the same dtype.
        inv_divisor: Scalar reciprocal ``1 / (M * (M - 1))`` or ``1 / M^2``.

    Returns:
        Per-sample CRPS array of shape ``(n_samples,)``.
    """
    divisor = _per_sample_pow2_divisor(pred, target)
    pred_s = pred / divisor[:, None]
    target_s = target / divisor
    forecast_error = jnp.mean(jnp.abs(pred_s - target_s[:, None]), axis=1)
    pairwise_sum = jnp.sum(jnp.abs(pred_s[:, :, None] - pred_s[:, None, :]), axis=(1, 2))
    return divisor * (forecast_error - 0.5 * inv_divisor * pairwise_sum)


@_per_sample_crps_scaled.defjvp
def _per_sample_crps_scaled_jvp(
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Evaluate primal and exact tie-consistent subgradient JVP of :func:`_per_sample_crps_scaled`.

    Args:
        primals: Tuple ``(pred, target, inv_divisor)``.
        tangents: Tuple ``(t_pred, t_target, t_inv_divisor)``.

    Returns:
        Pair ``(primal, tangent)`` each of shape ``(n_samples,)``.
    """
    pred, target, inv_divisor = primals
    t_pred, t_target, _ = tangents
    dtype = pred.dtype
    one = jnp.ones((), dtype=dtype)
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    primal = _per_sample_crps_scaled(pred, target, inv_divisor)
    fe_subgrad = jnp.where(
        jnp.isnan(pred) | jnp.isnan(target[:, None]),
        nan,
        jnp.where(pred >= target[:, None], one, -one),
    )
    d_fe = jnp.mean(fe_subgrad * (t_pred - t_target[:, None]), axis=1)
    gt = jnp.sum(pred[:, :, None] > pred[:, None, :], axis=2)
    lt = jnp.sum(pred[:, :, None] < pred[:, None, :], axis=2)
    row_has_nan = jnp.any(jnp.isnan(pred), axis=1, keepdims=True)
    row_sign_sum = jnp.where(row_has_nan, nan, (gt - lt).astype(dtype))
    d_pairwise = 2.0 * jnp.sum(t_pred * row_sign_sum, axis=1)
    return primal, d_fe - 0.5 * inv_divisor * d_pairwise


def per_sample_crps(pred: jax.Array, target: jax.Array, *, fair: bool) -> jax.Array:
    """Compute per-sample empirical (``fair=False``) or Ferro 2014 fair (``fair=True``) CRPS.

    Args:
        pred: Sanitized ensemble array of shape ``(n_samples, n_members)``.
        target: Sanitized target vector of shape ``(n_samples,)``.
        fair: If ``True``, divide pairwise spread by ``M * (M - 1)``; otherwise ``M * M``.

    Returns:
        Per-sample CRPS array of shape ``(n_samples,)``.
    """
    n_members = pred.shape[1]
    denom = n_members * (n_members - 1) if fair else n_members * n_members
    inv_divisor = jnp.asarray(1.0 / denom, dtype=pred.dtype)
    return _per_sample_crps_scaled(pred, target, inv_divisor)
