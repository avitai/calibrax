"""Probabilistic forecast verification for ensemble and distributional predictions.

Every function is a pure ``jax.numpy`` computation and traces under ``jax.jit``,
``jax.grad`` and ``jax.vmap``. Scoring rules return the mean over samples, like the
rest of the Tier 0 surface; the histograms return bin counts.

References:
    * Gneiting & Raftery 2007, "Strictly proper scoring rules, prediction, and
      estimation" (JASA): CRPS, energy score, ranked probability score.
    * Ferro 2014, "Fair scores for ensemble forecasts": the finite-ensemble
      bias-corrected CRPS.
    * Hamill 2001, "Interpretation of rank histograms".
    * Fortin et al. 2014, "Why should ensemble spread match the RMSE of the ensemble
      mean?": the unbiased spread-skill ratio.
    * Diebold, Gunther & Tay 1998: the probability integral transform histogram.
    * Epstein 1969 and Murphy 1971: ranked probability score and skill score.
    * Murphy 1973: the reliability component of the Brier decomposition.
    * Ferro, Richardson & Weigel 2008: the fair ensemble ranked probability score.
    * Scheuerer & Hamill 2015, "Variogram-based proper scoring rules for
      probabilistic forecasts of multivariate quantities" (*Mon. Wea. Rev.*
      143(4), 1321-1334): the multivariate variogram score.
    * Lang et al. 2024, "AIFS-CRPS: Ensemble forecasting using a model trained
      with a loss function based on the Continuous Ranked Probability Score"
      (arXiv:2412.15832): the almost-fair CRPS.
    * Allen, Ziegel & Ginsbourger 2024, "Evaluating forecasts for high-impact
      events using transformed kernel scores" (*QJRMS* 150, 10.1002/qj.4647):
      threshold-weighted CRPS via chaining functions.
    * Czado, Gneiting & Held 2009 / Gneiting & Ranjan 2013: exchangeable
      ensemble probability integral transform (PIT).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.core import Tracer
from jax.custom_derivatives import SymbolicZero
from jax.scipy.stats.norm import cdf as _norm_cdf
from jax.typing import ArrayLike
from substrax.rng import require_key
from substrax.solver import nan_when_false

from calibrax.metrics._utils import (
    _per_sample_pow2_divisor,
    _prepare_arrays,
    _prepare_ensemble_arrays,
    _prepare_multivariate_ensemble_arrays,
    _promote_working_float,
    reduce_values,
    safe_norm,
    safe_root,
    sample_keep_mask,
    sample_weights,
    sanitize_sample_inputs,
)
from calibrax.metrics.functional._crps import per_sample_crps


def fair_crps(  # noqa: DOC502  # raised by _prepare_ensemble_arrays, sanitize_sample_inputs, reduce_values
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> jax.Array:
    """Fair (finite-ensemble bias-corrected) CRPS per Ferro 2014.

    Replaces the ``1/M^2`` averaging of the pairwise spread in the empirical CRPS
    with the unbiased ``1/(M(M-1))`` estimator, so the score no longer shrinks
    with the ensemble size; it recovers the population CRPS as ``M`` grows.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: (-inf, inf); the unbiased spread can exceed the error term.
        Proper scoring rule for probabilistic forecasts.

    Args:
        predictions: Forecast ensemble with shape ``(n_samples, n_members)``.
        targets: Observed targets with shape ``(n_samples,)``.
        mask: Samples to keep (boolean, shape ``(n_samples,)`` or scalar), or
            ``None`` for all samples.
        weights: Per-sample weights (shape ``(n_samples,)`` or scalar), or
            ``None`` for unit weights.
        reduction: One of ``"none"``, ``"mean"``, ``"sum"``, ``"batch_sum"``.

    Returns:
        Reduced fair CRPS as a scalar JAX array, or per-sample values when
        ``reduction="none"``.

    Raises:
        ValueError: If inputs do not have compatible ensemble forecast shapes,
            ``mask`` / ``weights`` are not per sample, or ``reduction`` is invalid.
    """
    pred, target = _prepare_ensemble_arrays(predictions, targets)
    keep_mask = sample_keep_mask(pred, target, mask=mask, weights=weights)
    return reduce_values(
        per_sample_crps(pred, target, fair=True, keep_mask=keep_mask),
        mask=mask,
        weights=weights,
        reduction=reduction,
    )


def almost_fair_crps(  # noqa: DOC502  # raised by helpers
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    alpha: float = 0.95,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> jax.Array:
    """Almost-fair CRPS interpolating fair and empirical CRPS (Lang et al. 2024).

    Computes ``afCRPS_alpha = alpha * fair_crps + (1 - alpha) * crps`` in a single
    ``O(N * M log M)`` adjacent-gap pass with ``O(N * M)`` reverse-mode AD memory.
    At ``alpha = 0.95`` (Lang et al. 2024, arXiv:2412.15832) it eliminates the
    pathological single-member outlier degeneracy of pure fair CRPS during training
    while remaining nearly unbiased. Reduces identically to :func:`fair_crps` at
    ``alpha = 1.0`` and empirical :func:`~calibrax.metrics.functional.regression.crps`
    at ``alpha = 0.0``.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: (-inf, inf) for ``alpha > 0``; [0, inf) for ``alpha = 0``.

    Args:
        predictions: Forecast ensemble with shape ``(n_samples, n_members)``.
        targets: Observed targets with shape ``(n_samples,)``.
        alpha: Fairness interpolation weight in ``[0.0, 1.0]`` (default ``0.95``).
        mask: Samples to keep (boolean, shape ``(n_samples,)`` or scalar), or
            ``None`` for all samples.
        weights: Per-sample weights (shape ``(n_samples,)`` or scalar), or
            ``None`` for unit weights.
        reduction: One of ``"none"``, ``"mean"``, ``"sum"``, ``"batch_sum"``.

    Returns:
        Reduced almost-fair CRPS as a scalar JAX array, or per-sample values when
        ``reduction="none"``.

    Raises:
        ValueError: If ``alpha`` is outside ``[0, 1]``, inputs do not have compatible
            ensemble shapes, ``mask`` / ``weights`` are invalid, or ``reduction`` is invalid.
    """
    if isinstance(alpha, bool) or not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0):
        msg = f"alpha must be finite and in [0, 1], got {alpha}"
        raise ValueError(msg)
    pred, target = _prepare_ensemble_arrays(predictions, targets)
    keep_mask = sample_keep_mask(pred, target, mask=mask, weights=weights)
    return reduce_values(
        per_sample_crps(pred, target, alpha=float(alpha), keep_mask=keep_mask),
        mask=mask,
        weights=weights,
        reduction=reduction,
    )


def threshold_weighted_crps(  # noqa: DOC502, PLR0913  # raised by helpers; keyword-only options
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    lower: float | ArrayLike | None = None,
    upper: float | ArrayLike | None = None,
    chaining_fn: Callable[[jax.Array], jax.Array] | None = None,
    fair: bool = True,
    alpha: float | None = None,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> jax.Array:
    """Threshold-weighted CRPS via the chaining representation (Allen et al. 2024).

    By Allen, Ziegel & Ginsbourger (2024, *QJRMS*, Theorem 1), for any non-negative
    weight function ``w(z) >= 0`` with monotone chaining function
    ``v(z) = integral_0^z w(u) du``, ``twCRPS(F, y; v) = CRPS(v_# F, v(y))``.
    Specifying ``lower`` and/or ``upper`` applies the indicator-weight chaining map
    ``v(z) = clip(z, lower, upper)`` (e.g., ``lower=a`` weights the upper tail
    ``z >= a``; ``upper=b`` weights the lower tail ``z <= b``); alternatively, pass a
    custom monotone ``chaining_fn``.

    Note:
        Direction: LOWER (0.0 = perfect).
        Proper scoring rule for tail-focused probabilistic forecast evaluation.

    Args:
        predictions: Forecast ensemble with shape ``(n_samples, n_members)``.
        targets: Observed targets with shape ``(n_samples,)``.
        lower: Optional lower threshold ``a`` for ``v(z) = max(z, a)`` (broadcastable
            to ``targets.shape``). Mutually exclusive with ``chaining_fn``.
        upper: Optional upper threshold ``b`` for ``v(z) = min(z, b)`` (broadcastable
            to ``targets.shape``). Mutually exclusive with ``chaining_fn``.
        chaining_fn: Optional monotone chaining map ``v: Array -> Array`` applied to
            both ``predictions`` and ``targets``. Mutually exclusive with
            ``lower`` / ``upper``.
        fair: Used when ``alpha`` is ``None`` (``True`` -> Ferro 2014 fair CRPS,
            ``False`` -> empirical CRPS).
        alpha: Optional explicit fairness weight in ``[0, 1]`` overriding ``fair``.
        mask: Samples to keep (boolean, shape ``(n_samples,)`` or scalar), or
            ``None`` for all samples.
        weights: Per-sample weights (shape ``(n_samples,)`` or scalar), or
            ``None`` for unit weights.
        reduction: One of ``"none"``, ``"mean"``, ``"sum"``, ``"batch_sum"``.

    Returns:
        Reduced threshold-weighted CRPS as a scalar JAX array, or per-sample values
        when ``reduction="none"``.

    Raises:
        ValueError: If ``chaining_fn`` is combined with ``lower``/``upper``, none of
            ``lower``/``upper``/``chaining_fn`` is provided, ``alpha`` is outside
            ``[0, 1]``, or inputs have invalid shapes.
    """
    if chaining_fn is not None and (lower is not None or upper is not None):
        msg = "chaining_fn is mutually exclusive with lower and upper thresholds"
        raise ValueError(msg)
    if chaining_fn is None and lower is None and upper is None:
        msg = "provide at least one of lower, upper, or chaining_fn"
        raise ValueError(msg)
    if alpha is not None and (
        isinstance(alpha, bool) or not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0)
    ):
        msg = f"alpha must be finite and in [0, 1], got {alpha}"
        raise ValueError(msg)

    pred, target = _prepare_ensemble_arrays(predictions, targets)
    keep_mask = sample_keep_mask(pred, target, mask=mask, weights=weights)
    if chaining_fn is not None:
        if keep_mask is not None and pred.shape[0] > 0:
            # Anchor excluded rows to the first active sample so chaining functions with
            # singularities at 0 (e.g. log) remain finite in both values and gradients.
            first_idx = jnp.argmax(keep_mask)
            any_keep = jnp.any(keep_mask)
            pred_anchor = jnp.where(any_keep, pred[first_idx], jnp.zeros_like(pred[0]))
            tgt_anchor = jnp.where(any_keep, target[first_idx], jnp.zeros_like(target[0]))
            safe_pred = jnp.where(keep_mask[:, None], pred, pred_anchor[None, :])
            safe_target = jnp.where(keep_mask, target, tgt_anchor)
        else:
            safe_pred, safe_target = pred, target
        v_pred = jnp.asarray(chaining_fn(safe_pred), dtype=pred.dtype)
        v_target = jnp.asarray(chaining_fn(safe_target), dtype=target.dtype)
    else:
        lo_t = (
            None
            if lower is None
            else jnp.broadcast_to(jnp.asarray(lower, dtype=target.dtype), target.shape)
        )
        hi_t = (
            None
            if upper is None
            else jnp.broadcast_to(jnp.asarray(upper, dtype=target.dtype), target.shape)
        )
        if (
            lo_t is not None
            and hi_t is not None
            and not isinstance(lo_t, Tracer)
            and not isinstance(hi_t, Tracer)
        ):
            check_mask = keep_mask if keep_mask is not None else jnp.ones(target.shape, dtype=bool)
            if bool(
                jnp.any(check_mask & (~jnp.isfinite(lo_t) | ~jnp.isfinite(hi_t) | (lo_t >= hi_t)))
            ):
                msg = "threshold_weighted_crps requires finite lower < upper on active samples"
                raise ValueError(msg)
        v_pred, v_target = pred, target
        if lo_t is not None:
            safe_lo = (
                jnp.where(keep_mask, lo_t, jnp.zeros_like(lo_t)) if keep_mask is not None else lo_t
            )
            v_pred = jnp.maximum(v_pred, safe_lo[:, None])
            v_target = jnp.maximum(v_target, safe_lo)
        if hi_t is not None:
            safe_hi = (
                jnp.where(keep_mask, hi_t, jnp.zeros_like(hi_t)) if keep_mask is not None else hi_t
            )
            v_pred = jnp.minimum(v_pred, safe_hi[:, None])
            v_target = jnp.minimum(v_target, safe_hi)

    return reduce_values(
        per_sample_crps(v_pred, v_target, fair=fair, alpha=alpha, keep_mask=keep_mask),
        mask=mask,
        weights=weights,
        reduction=reduction,
    )


def _tiled_energy_pairwise_mean(pred_s: jax.Array, *, member_chunk_size: int) -> jax.Array:
    """Compute ``mean_{i,j} ||X_i - X_j||`` in ``O(N * chunk * M * D)`` memory via ``lax.scan``."""
    n_samples, n_members, n_outputs = pred_s.shape
    dtype = pred_s.dtype
    chunk = min(member_chunk_size, n_members)
    n_chunks = math.ceil(n_members / chunk)
    padded_m = n_chunks * chunk
    pad = padded_m - n_members
    if pad > 0:
        pred_pad = jnp.concatenate(
            [pred_s, jnp.zeros((n_samples, pad, n_outputs), dtype=dtype)], axis=1
        )
        valid_mask = jnp.concatenate(
            [jnp.ones((n_members,), dtype=dtype), jnp.zeros((pad,), dtype=dtype)], axis=0
        )
    else:
        pred_pad = pred_s
        valid_mask = jnp.ones((n_members,), dtype=dtype)

    blocks = pred_pad.reshape(n_samples, n_chunks, chunk, n_outputs)
    blocks_first = jnp.swapaxes(blocks, 0, 1)  # (n_chunks, N, chunk, D)
    mask_blocks = valid_mask.reshape(n_chunks, chunk)

    @jax.checkpoint
    def _accum_block(
        total: jax.Array, block_and_mask: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, None]:
        blk, blk_mask = block_and_mask
        dists = safe_norm(blk[:, :, None, :] - pred_s[:, None, :, :], axis=-1)
        block_sum = jnp.sum(dists * blk_mask[None, :, None], axis=(1, 2))
        return total + block_sum, None

    total_sum, _ = jax.lax.scan(
        _accum_block,
        jnp.zeros((n_samples,), dtype=dtype),
        (blocks_first, mask_blocks),
    )
    m_f = jnp.asarray(float(n_members), dtype=dtype)
    return total_sum / (m_f * m_f)


def energy_score(  # noqa: DOC502  # raised by _prepare_multivariate_ensemble_arrays, sanitize_sample_inputs, reduce_values
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    member_chunk_size: int | None = None,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> jax.Array:
    """Energy score of a multivariate ensemble forecast (Gneiting & Raftery 2007).

    ``ES = mean_i ||X_i - y|| - 0.5 * mean_{i,j} ||X_i - X_j||`` with the Euclidean
    norm, averaged over samples. Reduces to the empirical CRPS for one output.
    Pass ``member_chunk_size`` to stream pairwise norms across member blocks in
    ``O(N * member_chunk_size * M * D)`` memory instead of ``O(N * M^2 * D)``.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, inf).
        Proper scoring rule for multivariate probabilistic forecasts.

    Args:
        predictions: Ensemble with shape ``(n_samples, n_members, n_outputs)``.
        targets: Observed targets with shape ``(n_samples, n_outputs)``.
        member_chunk_size: Optional positive block size along the member axis for
            tiled pairwise reduction. ``None`` computes the full pairwise tensor.
        mask: Samples to keep (boolean, shape ``(n_samples,)`` or scalar), or
            ``None`` for all samples.
        weights: Per-sample weights (shape ``(n_samples,)`` or scalar), or
            ``None`` for unit weights.
        reduction: One of ``"none"``, ``"mean"``, ``"sum"``, ``"batch_sum"``.

    Returns:
        Reduced energy score as a scalar JAX array, or per-sample values when
        ``reduction="none"``.

    Raises:
        ValueError: If ``member_chunk_size`` is not positive, inputs do not have
            compatible multivariate ensemble shapes, ``mask`` / ``weights`` are not
            per sample, or ``reduction`` is invalid.
    """
    if member_chunk_size is not None and (
        isinstance(member_chunk_size, bool)
        or not isinstance(member_chunk_size, int)
        or member_chunk_size < 1
    ):
        msg = f"member_chunk_size must be a positive integer or None, got {member_chunk_size}"
        raise ValueError(msg)
    pred, target = _prepare_multivariate_ensemble_arrays(predictions, targets)
    pred, target = sanitize_sample_inputs(pred, target, mask=mask, weights=weights)
    divisor = _per_sample_pow2_divisor(pred, target)
    pred_s = pred / divisor[:, None, None]
    target_s = target / divisor[:, None]
    forecast_error = jnp.mean(safe_norm(pred_s - target_s[:, None, :], axis=-1), axis=1)
    if member_chunk_size is None:
        # Each member's distance to itself is 0, so a bare norm made the gradient NaN everywhere.
        pairwise_mean = jnp.mean(
            safe_norm(pred_s[:, :, None, :] - pred_s[:, None, :, :], axis=-1), axis=(1, 2)
        )
    else:
        pairwise_mean = _tiled_energy_pairwise_mean(pred_s, member_chunk_size=member_chunk_size)
    half = jnp.asarray(0.5, dtype=pred.dtype)
    return reduce_values(
        divisor * (forecast_error - half * pairwise_mean),
        mask=mask,
        weights=weights,
        reduction=reduction,
    )


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _safe_abs_power(diff: jax.Array, order: float) -> jax.Array:
    """Compute ``|diff|**order`` with finite zero at ``diff == 0`` and near-tie-safe JVP."""
    abs_diff = jnp.abs(diff)
    if order == 0.5:  # noqa: PLR2004  # standard Scheuerer-Hamill square-root variogram order
        return safe_root(abs_diff)
    if order == 1.0:
        return abs_diff
    if order > 1.0:
        return abs_diff**order
    # Guard only exact zero (NaN == 0.0 is False, preserving NaN propagation).
    is_zero = diff == 0.0
    safe_x = jnp.where(is_zero, jnp.ones_like(abs_diff), abs_diff)
    return jnp.where(is_zero, jnp.zeros_like(abs_diff), safe_x**order)


@_safe_abs_power.defjvp
def _safe_abs_power_jvp(
    order: float,
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Propagate exact primal with near-tie-guarded derivative :func:`_safe_abs_power_deriv`."""
    (diff,) = primals
    (t_diff,) = tangents
    return _safe_abs_power(diff, order), _safe_abs_power_deriv(diff, order) * t_diff


def _safe_abs_power_deriv(diff: jax.Array, order: float) -> jax.Array:
    """Compute ``d(|diff|**order)/d(diff)`` with near-tie Hessian floor and ``NaN`` propagation.

    For ``0 < order < 2`` (``order != 1``) on inputs already power-of-two rescaled to
    ``O(1)``, floors ``|diff|`` strictly in the derivative with ``hypot(|diff|, eps)``
    so exact ties and near-tied components never overflow first derivatives or Hessians
    while leaving the primal variogram score completely unbiased and affecting derivatives
    away from ties by less than ``eps^2``.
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
    deriv = order_f * jnp.sign(diff) * (safe_abs ** (order - 1.0))
    return jnp.where(is_zero, zero, deriv)


def _scale_by_pow2_power(values: jax.Array, divisor: jax.Array, exponent: float) -> jax.Array:
    """Multiply ``values`` by ``divisor ** exponent`` without powers larger than ``divisor``.

    Factors ``|exponent|`` into ``ceil(|exponent|)`` steps of magnitude ``<= 1`` so
    every intermediate factor stays within the normal range of ``divisor`` and exact
    integer exponents perform pure power-of-two exponent shifts.
    """
    if exponent == 0.0:
        return values
    abs_exp = abs(exponent)
    n_factors = max(1, math.ceil(abs_exp))
    step_exp = abs_exp / n_factors
    factor = divisor if step_exp == 1.0 else divisor**step_exp
    if exponent > 0.0:
        if n_factors <= 8:  # noqa: PLR2004
            out = values
            for _ in range(n_factors):
                out = factor * out
            return out
        return jax.lax.fori_loop(0, n_factors, lambda _, acc: factor * acc, values)
    if n_factors <= 8:  # noqa: PLR2004
        out = values
        for _ in range(n_factors):
            out = out / factor
        return out
    return jax.lax.fori_loop(0, n_factors, lambda _, acc: acc / factor, values)


def _welford_pair_stats(
    pred_s: jax.Array,
    *,
    order: float,
    fair: bool,
) -> tuple[jax.Array, jax.Array]:
    """Stream member-wise Welford mean and ``M2`` of ``|X_{m,i} - X_{m,j}|^order`` in ``O(N D^2)``."""
    n_samples, n_members, n_outputs = pred_s.shape
    dtype = pred_s.dtype
    init_mean = jnp.zeros((n_samples, n_outputs, n_outputs), dtype=dtype)
    init_m2 = jnp.zeros((n_samples, n_outputs, n_outputs), dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    def _step(
        carry: tuple[jax.Array, jax.Array],
        member_and_idx: tuple[jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        mean_acc, m2_acc = carry
        x_m, idx = member_and_idx
        z_m = _safe_abs_power(x_m[:, :, None] - x_m[:, None, :], order)
        count = idx.astype(dtype) + one
        delta = z_m - mean_acc
        new_mean = mean_acc + delta / count
        new_m2 = m2_acc + delta * (z_m - new_mean) if fair else m2_acc
        return (new_mean, new_m2), None

    (mean_pair, m2_pair), _ = jax.lax.scan(
        _step,
        (init_mean, init_m2),
        (jnp.swapaxes(pred_s, 0, 1), jnp.arange(n_members)),
    )
    return mean_pair, m2_pair


def _variogram_pair_sq(
    target_s: jax.Array,
    mean_pair: jax.Array,
    m2_pair: jax.Array,
    *,
    n_members: int,
    order: float,
    fair: bool,
) -> tuple[jax.Array, jax.Array]:
    """Compute observed pairwise differences and (optionally fair) squared variogram terms."""
    obs_pair = _safe_abs_power(target_s[:, :, None] - target_s[:, None, :], order)
    pair_sq = (obs_pair - mean_pair) ** 2
    if fair:
        pair_sq = pair_sq - m2_pair / float(n_members * (n_members - 1))
    return obs_pair, pair_sq


def _variogram_pred_partial(
    pred_s: jax.Array,
    mean_pair: jax.Array,
    residual: jax.Array,
    w_sym: jax.Array,
    *,
    order: float,
    fair: bool,
) -> jax.Array:
    """Stream exact ``d(scaled_vs)/d(pred_s)`` across members in ``O(N D^2)`` temporary memory."""
    n_members = pred_s.shape[1]
    base_coeff = (-2.0 / float(n_members)) * w_sym[None, :, :] * residual
    fair_scale = -2.0 / float(n_members * (n_members - 1))

    def _member_grad(_carry: None, x_m: jax.Array) -> tuple[None, jax.Array]:
        diff_m = x_m[:, :, None] - x_m[:, None, :]
        dphi_m = _safe_abs_power_deriv(diff_m, order)
        coeff = base_coeff
        if fair:
            z_m = _safe_abs_power(diff_m, order)
            coeff = coeff + (fair_scale * w_sym[None, :, :]) * (z_m - mean_pair)
        return None, jnp.sum(coeff * dphi_m, axis=-1)

    _, g_members_first = jax.lax.scan(_member_grad, None, jnp.swapaxes(pred_s, 0, 1))
    return jnp.swapaxes(g_members_first, 0, 1)


@functools.partial(jax.custom_jvp, nondiff_argnums=(3, 4))
def _variogram_per_sample(
    pred: jax.Array,
    target: jax.Array,
    pair_weights: jax.Array | None,
    order: float,
    fair: bool,
) -> jax.Array:
    """Per-sample variogram score in ``O(N D^2)`` memory with overflow-free ``s^(2p)`` scaling."""
    divisor = _per_sample_pow2_divisor(pred, target)
    pred_s = pred / divisor[:, None, None]
    target_s = target / divisor[:, None]
    mean_pair, m2_pair = _welford_pair_stats(pred_s, order=order, fair=fair)
    _, pair_sq = _variogram_pair_sq(
        target_s, mean_pair, m2_pair, n_members=pred_s.shape[1], order=order, fair=fair
    )
    weighted_sq = pair_sq * pair_weights[None, :, :] if pair_weights is not None else pair_sq
    return _scale_by_pow2_power(jnp.sum(weighted_sq, axis=(-2, -1)), divisor, 2.0 * order)


@functools.partial(_variogram_per_sample.defjvp, symbolic_zeros=True)
def _variogram_per_sample_jvp(
    order: float,
    fair: bool,
    primals: tuple[jax.Array, jax.Array, jax.Array | None],
    tangents: tuple[
        jax.Array | SymbolicZero, jax.Array | SymbolicZero, jax.Array | SymbolicZero | None
    ],
) -> tuple[jax.Array, jax.Array]:
    """Closed-form ``O(N D^2)`` JVP scaling primal partials by ``s^(2p - 1)`` before contraction."""
    pred, target, pair_weights = primals
    pred_dot, target_dot, fw_dot = tangents
    divisor = _per_sample_pow2_divisor(pred, target)
    pred_s = pred / divisor[:, None, None]
    target_s = target / divisor[:, None]
    n_members = pred_s.shape[1]
    mean_pair, m2_pair = _welford_pair_stats(pred_s, order=order, fair=fair)
    obs_pair, pair_sq = _variogram_pair_sq(
        target_s, mean_pair, m2_pair, n_members=n_members, order=order, fair=fair
    )
    weighted_sq = pair_sq * pair_weights[None, :, :] if pair_weights is not None else pair_sq
    primal_out = _scale_by_pow2_power(jnp.sum(weighted_sq, axis=(-2, -1)), divisor, 2.0 * order)

    tangent_out = jnp.zeros_like(primal_out)
    w_sym = (
        pair_weights + pair_weights.T
        if pair_weights is not None
        else jnp.full((pred.shape[2], pred.shape[2]), 2.0, dtype=pred.dtype)
    )
    residual = obs_pair - mean_pair

    if not isinstance(pred_dot, SymbolicZero):
        g_pred_s = _variogram_pred_partial(
            pred_s, mean_pair, residual, w_sym, order=order, fair=fair
        )
        g_pred = _scale_by_pow2_power(g_pred_s, divisor[:, None, None], 2.0 * order - 1.0)
        tangent_out = tangent_out + jnp.sum(g_pred * pred_dot, axis=(1, 2))

    if not isinstance(target_dot, SymbolicZero):
        diff_y = target_s[:, :, None] - target_s[:, None, :]
        dphi_y = _safe_abs_power_deriv(diff_y, order)
        g_target_s = jnp.sum((2.0 * w_sym[None, :, :] * residual) * dphi_y, axis=-1)
        g_target = _scale_by_pow2_power(g_target_s, divisor[:, None], 2.0 * order - 1.0)
        tangent_out = tangent_out + jnp.sum(g_target * target_dot, axis=-1)

    if pair_weights is not None and fw_dot is not None and not isinstance(fw_dot, SymbolicZero):
        g_fw = _scale_by_pow2_power(pair_sq, divisor[:, None, None], 2.0 * order)
        tangent_out = tangent_out + jnp.sum(g_fw * fw_dot[None, :, :], axis=(-2, -1))

    return primal_out, tangent_out


def _pad_variogram_feature_blocks(
    pred_s: jax.Array,
    target_s: jax.Array,
    pair_weights: jax.Array | None,
    *,
    feature_chunk_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None, int]:
    """Pad and reshape output-feature blocks for tiled variogram evaluation."""
    n_samples, n_members, n_outputs = pred_s.shape
    dtype = pred_s.dtype
    chunk = min(feature_chunk_size, n_outputs)
    n_chunks = math.ceil(n_outputs / chunk)
    pad = n_chunks * chunk - n_outputs
    if pad > 0:
        pred_pad = jnp.concatenate(
            [pred_s, jnp.zeros((n_samples, n_members, pad), dtype=dtype)], axis=2
        )
        tgt_pad = jnp.concatenate([target_s, jnp.zeros((n_samples, pad), dtype=dtype)], axis=1)
        row_mask = jnp.concatenate(
            [jnp.ones((n_outputs,), dtype=dtype), jnp.zeros((pad,), dtype=dtype)], axis=0
        )
    else:
        pred_pad, tgt_pad, row_mask = pred_s, target_s, jnp.ones((n_outputs,), dtype=dtype)

    if pair_weights is not None:
        fw_pad = (
            jnp.concatenate([pair_weights, jnp.zeros((pad, n_outputs), dtype=dtype)], axis=0)
            if pad > 0
            else pair_weights
        )
        fw_blocks: jax.Array | None = fw_pad.reshape(n_chunks, chunk, n_outputs)
    else:
        fw_blocks = None

    pred_blocks = jnp.transpose(
        pred_pad.reshape(n_samples, n_members, n_chunks, chunk), (2, 0, 1, 3)
    )
    tgt_blocks = jnp.transpose(tgt_pad.reshape(n_samples, n_chunks, chunk), (1, 0, 2))
    return pred_blocks, tgt_blocks, row_mask.reshape(n_chunks, chunk), fw_blocks, chunk


def _tiled_variogram_per_sample(
    pred: jax.Array,
    target: jax.Array,
    pair_weights: jax.Array | None,
    *,
    order: float,
    fair: bool,
    feature_chunk_size: int,
) -> jax.Array:
    """Stream variogram score over output-feature blocks in ``O(N * chunk * D)`` memory."""
    n_samples, n_members, n_outputs = pred.shape
    dtype = pred.dtype
    divisor = _per_sample_pow2_divisor(pred, target)
    pred_s = pred / divisor[:, None, None]
    target_s = target / divisor[:, None]

    pred_blocks, tgt_blocks, mask_blocks, fw_blocks, chunk = _pad_variogram_feature_blocks(
        pred_s, target_s, pair_weights, feature_chunk_size=feature_chunk_size
    )
    one = jnp.ones((), dtype=dtype)
    m_fair_denom = jnp.asarray(float(n_members * (n_members - 1)), dtype=dtype)

    @jax.checkpoint
    def _scan_fn(
        acc: jax.Array,
        inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array | None],
    ) -> tuple[jax.Array, None]:
        p_blk, t_blk, r_mask, w_blk = inputs
        init_m = jnp.zeros((n_samples, chunk, n_outputs), dtype=dtype)
        init_m2 = jnp.zeros((n_samples, chunk, n_outputs), dtype=dtype)

        @jax.checkpoint
        def _member_step(
            carry: tuple[jax.Array, jax.Array],
            m_inputs: tuple[jax.Array, jax.Array, jax.Array],
        ) -> tuple[tuple[jax.Array, jax.Array], None]:
            mean_acc, m2_acc = carry
            xb_m, xf_m, idx = m_inputs
            z_m = _safe_abs_power(xb_m[:, :, None] - xf_m[:, None, :], order)
            count = idx.astype(dtype) + one
            delta = z_m - mean_acc
            new_mean = mean_acc + delta / count
            new_m2 = m2_acc + delta * (z_m - new_mean) if fair else m2_acc
            return (new_mean, new_m2), None

        (mean_blk, m2_blk), _ = jax.lax.scan(
            _member_step,
            (init_m, init_m2),
            (jnp.swapaxes(p_blk, 0, 1), jnp.swapaxes(pred_s, 0, 1), jnp.arange(n_members)),
        )
        obs_blk = _safe_abs_power(t_blk[:, :, None] - target_s[:, None, :], order)
        pair_sq = (obs_blk - mean_blk) ** 2
        if fair:
            pair_sq = pair_sq - m2_blk / m_fair_denom
        if w_blk is not None:
            pair_sq = pair_sq * w_blk[None, :, :]
        pair_sq = pair_sq * r_mask[None, :, None]
        return acc + jnp.sum(pair_sq, axis=(-2, -1)), None

    total_scaled, _ = jax.lax.scan(
        _scan_fn,
        jnp.zeros((n_samples,), dtype=dtype),
        (pred_blocks, tgt_blocks, mask_blocks, fw_blocks),
    )
    return _scale_by_pow2_power(total_scaled, divisor, 2.0 * order)


def variogram_score(  # noqa: DOC502, PLR0913  # helpers raise ValueError; keyword-only options
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    order: float = 0.5,
    fair: bool = False,
    feature_weights: ArrayLike | None = None,
    feature_chunk_size: int | None = None,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> jax.Array:
    """Variogram score of order ``p`` for multivariate ensembles (Scheuerer & Hamill 2015).

    ``VS_p = sum_{i,j} w_{i,j} (|y_i - y_j|^p - mean_m |X_{m,i} - X_{m,j}|^p)^2``
    averaged over samples. Unlike :func:`energy_score`, the variogram score is
    directly sensitive to misspecified cross-component correlations.

    When ``fair=True``, subtracts the unbiased finite-ensemble correction
    ``Var_m(|X_{m,i} - X_{m,j}|^p, ddof=1) / M`` per pair ``(i, j)``, which equals
    the pairwise fair estimator ``E_1 - 0.5 * E_2`` algebraically while reducing
    compute from ``O(N M^2 D^2)`` to ``O(N M D^2)``. Member-wise Welford streaming
    and closed-form ``custom_jvp`` partials keep both forward and reverse-mode
    temporary memory at ``O(N D^2)`` independent of ``M`` (or ``O(N * feature_chunk_size * D)``
    when ``feature_chunk_size`` is set).

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: ``[0, inf)`` for ``fair=False``; ``(-inf, inf)`` for ``fair=True``.
        Proper scoring rule for multivariate probabilistic forecasts.

    Args:
        predictions: Ensemble with shape ``(n_samples, n_members, n_outputs)``.
        targets: Observed targets with shape ``(n_samples, n_outputs)``.
        order: Positive variogram exponent ``p`` (default ``0.5`` per Scheuerer &
            Hamill 2015).
        fair: Subtract the finite-ensemble variance bias ``Var / M`` per pair.
        feature_weights: Optional pairwise weight matrix of shape
            ``(n_outputs, n_outputs)``; defaults to all ones.
        feature_chunk_size: Optional positive block size along the output-feature
            axis for tiled ``O(N * feature_chunk_size * D)`` memory evaluation.
        mask: Samples to keep (boolean, shape ``(n_samples,)`` or scalar), or
            ``None`` for all samples.
        weights: Per-sample weights (shape ``(n_samples,)`` or scalar), or
            ``None`` for unit weights.
        reduction: One of ``"none"``, ``"mean"``, ``"sum"``, ``"batch_sum"``.

    Returns:
        Reduced variogram score as a scalar JAX array, or per-sample values when
        ``reduction="none"``.

    Raises:
        ValueError: If ``order`` is not finite and positive, ``feature_chunk_size``
            is invalid, ``predictions`` / ``targets`` do not have compatible
            multivariate ensemble shapes, ``feature_weights`` does not have shape
            ``(n_outputs, n_outputs)``, ``mask`` / ``weights`` are not per sample,
            or ``reduction`` is invalid.
    """
    if isinstance(order, bool) or not math.isfinite(order) or order <= 0.0:
        msg = f"order must be a finite positive float, got {order}"
        raise ValueError(msg)
    if feature_chunk_size is not None and (
        isinstance(feature_chunk_size, bool)
        or not isinstance(feature_chunk_size, int)
        or feature_chunk_size < 1
    ):
        msg = f"feature_chunk_size must be a positive integer or None, got {feature_chunk_size}"
        raise ValueError(msg)
    pred, target = _prepare_multivariate_ensemble_arrays(predictions, targets)
    n_outputs = pred.shape[2]
    pair_weights: jax.Array | None = None
    if feature_weights is not None:
        raw_fw = jnp.asarray(feature_weights)
        if raw_fw.shape != (n_outputs, n_outputs):
            msg = f"feature_weights must have shape {(n_outputs, n_outputs)}, got {raw_fw.shape}"
            raise ValueError(msg)
        pred, target, pair_weights = _promote_working_float(pred, target, raw_fw)

    pred, target = sanitize_sample_inputs(pred, target, mask=mask, weights=weights)
    if feature_chunk_size is None:
        per_sample = jnp.asarray(_variogram_per_sample(pred, target, pair_weights, order, fair))
    else:
        per_sample = _tiled_variogram_per_sample(
            pred,
            target,
            pair_weights,
            order=order,
            fair=fair,
            feature_chunk_size=feature_chunk_size,
        )
    return reduce_values(per_sample, mask=mask, weights=weights, reduction=reduction)


def rank_histogram(predictions: ArrayLike, targets: ArrayLike) -> jax.Array:  # noqa: DOC502  # raised by _prepare_ensemble_arrays
    """Rank histogram of the targets within their ensembles (Hamill 2001).

    For each target, the rank is the number of ensemble members strictly below it,
    so a calibrated ensemble spreads the counts evenly over ``n_members + 1`` bins.

    Note:
        Returns bin counts, not a scalar, so it is not a registered metric.

    Args:
        predictions: Forecast ensemble with shape ``(n_samples, n_members)``.
        targets: Observed targets with shape ``(n_samples,)``.

    Returns:
        Integer counts with shape ``(n_members + 1,)``.

    Raises:
        ValueError: If inputs do not have compatible ensemble forecast shapes.
    """
    pred, target = _prepare_ensemble_arrays(predictions, targets)
    ranks = jnp.sum((pred < target[:, None]).astype(jnp.int32), axis=1)
    return jnp.bincount(ranks, length=pred.shape[1] + 1)


def spread_skill_ratio(  # noqa: DOC502  # raised by _prepare_ensemble_arrays, sanitize_sample_inputs
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> jax.Array:
    """Unbiased spread-skill ratio (Fortin et al. 2014).

    The root mean unbiased ensemble variance over the bias-corrected RMSE of the
    ensemble mean, ``sqrt(mean(Var(X, ddof=1)) / mean((mean(X) - y)^2 - Var/M))``,
    the estimators WeatherBenchX calls ``EnsembleRootMeanVariance`` and
    ``UnbiasedEnsembleMeanSquaredError``.

    No ``reduction`` parameter, matching :func:`r_squared`: this is a ratio of two
    weighted means over the sample rather than a reduction of per-sample scores. When
    every kept ensemble has zero spread (``mean_var == 0``) while ``unbiased_mse > 0``,
    the deterministic ensemble has ratio ``0.0`` and ``d(Var)/dp == 0`` at identical
    members, so :func:`~calibrax.metrics._utils.safe_root` assigns the zero subgradient
    at the origin across both unweighted and weighted paths instead of ``0 * inf = NaN``.

    Note:
        Direction: NEUTRAL; 1.0 is calibrated dispersion, below 1 is
        under-dispersed, above 1 over-dispersed.
        Range: [0, inf), or ``nan`` when the bias-corrected error is not positive
        or when ``mask`` / ``weights`` select no samples.

    Args:
        predictions: Forecast ensemble with shape ``(n_samples, n_members)``.
        targets: Observed targets with shape ``(n_samples,)``.
        mask: Samples to keep (boolean, shape ``(n_samples,)`` or scalar), or
            ``None`` for all samples.
        weights: Per-sample weights (shape ``(n_samples,)`` or scalar), or
            ``None`` for unit weights.

    Returns:
        Scalar ratio as a JAX array, or ``NaN`` for an empty selection or
        non-positive unbiased MSE.

    Raises:
        ValueError: If inputs do not have compatible ensemble forecast shapes or
            ``mask`` / ``weights`` are not per sample.
    """
    pred, target = _prepare_ensemble_arrays(predictions, targets)
    n_members = pred.shape[1]
    if mask is None and weights is None:
        per_sample_variance = jnp.var(pred, axis=1, ddof=1)
        squared_error = (jnp.mean(pred, axis=1) - target) ** 2
        mean_var = jnp.mean(per_sample_variance)
        unbiased_mse = jnp.mean(squared_error - per_sample_variance / n_members)
        zero = jnp.zeros((), dtype=pred.dtype)
        one = jnp.ones((), dtype=pred.dtype)
        valid = unbiased_mse > zero
    else:
        raw_w = None if weights is None else jnp.asarray(weights)
        pred, target = sanitize_sample_inputs(pred, target, mask=mask, weights=raw_w)
        per_sample_variance = jnp.var(pred, axis=1, ddof=1)
        squared_error = (jnp.mean(pred, axis=1) - target) ** 2
        if raw_w is None:
            w = sample_weights(mask, None, (pred.shape[0],), dtype=pred.dtype)
        else:
            _, promoted_w = _promote_working_float(pred, raw_w)
            w = sample_weights(mask, promoted_w, (pred.shape[0],), dtype=promoted_w.dtype)
        zero = jnp.zeros((), dtype=w.dtype)
        one = jnp.ones((), dtype=w.dtype)
        w_sum = jnp.sum(w)
        safe_w_sum = jnp.where(w_sum > zero, w_sum, one)
        mean_var = jnp.sum(w * per_sample_variance) / safe_w_sum
        unbiased_mse = jnp.sum(w * (squared_error - per_sample_variance / n_members)) / safe_w_sum
        valid = (w_sum > zero) & (unbiased_mse > zero)
    safe_denom = jnp.where(valid, unbiased_mse, one)
    safe_ratio = jnp.where(valid, jnp.maximum(mean_var, zero) / safe_denom, zero)
    return nan_when_false(valid, safe_root(safe_ratio))


def exchangeable_ensemble_pit(  # noqa: DOC502  # raised by _prepare_ensemble_arrays / require_key
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    key: jax.Array | None = None,
) -> jax.Array:
    """Exchangeable ensemble probability integral transform (Czado et al. 2009; Gneiting & Ranjan 2013).

    Distinct from :func:`pit_histogram` (which evaluates a parametric Gaussian CDF and
    returns binned counts), this function returns per-sample continuous PIT values in
    ``[0, 1]`` for an exchangeable finite ensemble ``X_1, ..., X_M``:

    - With ``key`` given (validated via :func:`substrax.rng.require_key`), draws
      ``U ~ Uniform(0, 1)`` per sample and returns
      ``(n_lt + U * (n_eq + 1)) / (M + 1)``, which is exact ``Uniform(0, 1)``
      under exchangeability even in the presence of discrete ties.
    - With ``key=None``, returns the deterministic tie-symmetric mid-PIT
      ``(n_lt + 0.5 * (n_eq + 1)) / (M + 1)``.

    Note:
        Returns per-sample PIT values, not a scalar, so it is not a registered metric.

    Args:
        predictions: Forecast ensemble with shape ``(n_samples, n_members)``.
        targets: Observed targets with shape ``(n_samples,)``.
        key: Optional single JAX PRNG key for randomized tie-breaking.

    Returns:
        Per-sample PIT values in ``[0, 1]`` of shape ``(n_samples,)``.

    Raises:
        ValueError: If inputs do not have compatible ensemble forecast shapes.
        TypeError: If ``key`` is provided and is not a single JAX PRNG key.
    """
    pred, target = _prepare_ensemble_arrays(predictions, targets)
    dtype = pred.dtype
    n_samples, n_members = pred.shape
    t_col = target[:, None]
    n_lt = jnp.sum((pred < t_col).astype(dtype), axis=1)
    n_eq = jnp.sum((pred == t_col).astype(dtype), axis=1)
    one = jnp.ones((), dtype=dtype)
    denom = jnp.asarray(float(n_members + 1), dtype=dtype)
    if key is None:
        frac = jnp.asarray(0.5, dtype=dtype)
    else:
        draw_key = require_key(key, name="key")
        frac = jax.random.uniform(draw_key, shape=(n_samples,), dtype=dtype)
    pit = (n_lt + frac * (n_eq + one)) / denom
    has_nan = jnp.any(jnp.isnan(pred), axis=1) | jnp.isnan(target)
    return nan_when_false(~has_nan, pit)


def pit_histogram(  # noqa: DOC502  # raised by _prepare_arrays
    means: ArrayLike, variances: ArrayLike, targets: ArrayLike, *, num_bins: int = 10
) -> jax.Array:
    """Histogram of probability integral transform values under a Gaussian predictive.

    Bins ``F(y | mean, sqrt(variance))`` into ``num_bins`` equal-width bins over
    ``[0, 1]``; a calibrated predictive distribution gives a flat histogram.

    Note:
        Returns bin counts, not a scalar, so it is not a registered metric.

    Args:
        means: Predictive means with shape ``(n_samples,)``.
        variances: Predictive variances, same shape, strictly positive.
        targets: Observed values, same shape.
        num_bins: Number of equal-width bins over ``[0, 1]``.

    Returns:
        Integer counts with shape ``(num_bins,)``.

    Raises:
        ValueError: If the shapes do not match.
    """
    mean, target = _prepare_arrays(means, targets)
    variance, _ = _prepare_arrays(variances, targets)
    pit_values = _norm_cdf(target, loc=mean, scale=jnp.sqrt(variance))
    bin_index = jnp.minimum((pit_values * num_bins).astype(jnp.int32), num_bins - 1)
    return jnp.bincount(bin_index.reshape(-1), length=num_bins)


def ranked_probability_score(
    probabilities: ArrayLike,
    targets: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> jax.Array:
    """Ranked probability score for ordered categories (Epstein 1969).

    ``RPS = sum_k (F_k - O_k)^2`` where ``F_k`` is the cumulative predicted
    probability through class ``k`` and ``O_k`` the cumulative observation, averaged
    over leading sample dimensions.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, num_classes - 1].
        Proper scoring rule for ordinal categorical forecasts.

    Args:
        probabilities: Per-class probabilities with shape ``(*batch_shape, n_classes)``
            (including 1-D ``(n_classes,)`` paired with a scalar target or 2-D
            ``(n_samples, n_classes)``).
        targets: Integer class indices with shape ``(*batch_shape)`` (or scalar when
            ``batch_shape == (1,)``).
        mask: Samples to keep (boolean, shape ``(*batch_shape)`` or scalar), or
            ``None`` for all samples.
        weights: Per-sample weights (shape ``(*batch_shape)`` or scalar), or
            ``None`` for unit weights.
        reduction: One of ``"none"``, ``"mean"``, ``"sum"``, ``"batch_sum"``.

    Returns:
        Reduced RPS as a scalar JAX array, or per-sample values of shape
        ``(*batch_shape)`` when ``reduction="none"``.

    Raises:
        ValueError: If ``probabilities`` is 0-D or empty on its class axis, ``targets``
            does not match ``probabilities.shape[:-1]``, ``mask`` / ``weights`` are not
            per sample, or ``reduction`` is invalid.
    """
    (probs,) = _promote_working_float(jnp.asarray(probabilities))
    target = jnp.asarray(targets, dtype=jnp.int32)
    if probs.ndim < 1 or probs.shape[-1] < 1:
        msg = (
            "probabilities must have shape (..., n_classes) with n_classes >= 1, "
            f"got shape {probs.shape}"
        )
        raise ValueError(msg)
    batch_shape = probs.shape[:-1]
    if target.ndim == 0 and batch_shape == (1,):
        target = target[None]
    if target.shape != batch_shape:
        msg = (
            f"targets must have shape {batch_shape} matching probabilities.shape[:-1], "
            f"got shape {target.shape}"
        )
        raise ValueError(msg)
    one_hot = jax.nn.one_hot(target, probs.shape[-1], dtype=probs.dtype)
    probs, one_hot = sanitize_sample_inputs(
        probs,
        one_hot,
        mask=mask,
        weights=weights,
        sample_shape=batch_shape,
    )
    cumulative_probs = jnp.cumsum(probs, axis=-1)
    cumulative_obs = jnp.cumsum(one_hot, axis=-1)
    per_sample = jnp.sum((cumulative_probs - cumulative_obs) ** 2, axis=-1)
    return reduce_values(per_sample, mask=mask, weights=weights, reduction=reduction)


def event_reliability(  # noqa: DOC502  # raised by _prepare_arrays
    probabilities: ArrayLike, events: ArrayLike, *, num_bins: int = 10
) -> jax.Array:
    """Reliability component of the Brier decomposition (Murphy 1973).

    ``REL = (1/n) sum_k n_k (f_k - o_k)^2`` over ``num_bins`` equal-width bins of
    the forecast probability, where ``f_k`` is the mean forecast and ``o_k`` the
    observed event frequency in bin ``k``.

    Note:
        Direction: LOWER (0.0 = perfectly reliable).
        Range: [0, 1].

    Args:
        probabilities: Forecast event probabilities in ``[0, 1]``, shape ``(n,)``.
        events: Observed binary indicators, same shape.
        num_bins: Number of equal-width bins over ``[0, 1]``.

    Returns:
        Scalar reliability as a JAX array.

    Raises:
        ValueError: If the shapes do not match.
    """
    probs, observed = _prepare_arrays(probabilities, events)
    probs = probs.reshape(-1)
    observed = observed.reshape(-1).astype(probs.dtype)
    bin_index = jnp.minimum((probs * num_bins).astype(jnp.int32), num_bins - 1)
    one_hot = jax.nn.one_hot(bin_index, num_bins)
    counts = jnp.sum(one_hot, axis=0)
    safe_counts = jnp.maximum(counts, 1.0)
    mean_probs = jnp.sum(one_hot * probs[:, None], axis=0) / safe_counts
    mean_events = jnp.sum(one_hot * observed[:, None], axis=0) / safe_counts
    return jnp.sum(counts * (mean_probs - mean_events) ** 2) / probs.shape[0]


def ensemble_ranked_probability_score(  # noqa: DOC502  # raised by _prepare_ensemble_arrays, sanitize_sample_inputs, reduce_values
    predictions: ArrayLike,
    targets: ArrayLike,
    *,
    thresholds: ArrayLike,
    fair: bool = True,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> jax.Array:
    """Ranked probability score of a continuous ensemble at fixed thresholds.

    The empirical CDF of the ensemble and the step CDF of the target are compared
    at each threshold and the squared gaps summed. With ``fair=True`` the
    Ferro, Richardson & Weigel 2008 correction ``Var(F_k, ddof=1) / M`` is
    subtracted per threshold, so the expected score does not depend on the
    ensemble size.

    Note:
        Direction: LOWER (0.0 = perfect).
        Range: [0, num_thresholds] for the biased form; the fair form can be
        slightly negative.

    Args:
        predictions: Forecast ensemble with shape ``(n_samples, n_members)``.
        targets: Observed targets with shape ``(n_samples,)``.
        thresholds: Increasing threshold values with shape ``(num_thresholds,)``.
        fair: Apply the finite-ensemble debiasing.
        mask: Samples to keep (boolean, shape ``(n_samples,)`` or scalar), or
            ``None`` for all samples.
        weights: Per-sample weights (shape ``(n_samples,)`` or scalar), or
            ``None`` for unit weights.
        reduction: One of ``"none"``, ``"mean"``, ``"sum"``, ``"batch_sum"``.

    Returns:
        Reduced RPS as a scalar JAX array, or per-sample values when
        ``reduction="none"``.

    Raises:
        ValueError: If inputs do not have compatible ensemble forecast shapes,
            ``mask`` / ``weights`` are not per sample, or ``reduction`` is invalid.
    """
    pred, target = _prepare_ensemble_arrays(predictions, targets)
    pred, target, levels = _promote_working_float(pred, target, jnp.asarray(thresholds))
    pred, target = sanitize_sample_inputs(
        pred,
        target,
        mask=mask,
        weights=weights,
    )
    below = (pred[:, :, None] <= levels[None, None, :]).astype(pred.dtype)
    predicted_cdf = jnp.mean(below, axis=1)
    target_cdf = (target[:, None] <= levels[None, :]).astype(pred.dtype)
    squared_gap = (predicted_cdf - target_cdf) ** 2
    if fair:
        squared_gap = squared_gap - jnp.var(below, axis=1, ddof=1) / pred.shape[1]
    return reduce_values(
        jnp.sum(squared_gap, axis=-1), mask=mask, weights=weights, reduction=reduction
    )


def ranked_probability_skill_score(rps: ArrayLike, rps_reference: ArrayLike) -> jax.Array:
    """Ranked probability skill score against a reference forecast (Murphy 1971).

    ``RPSS = 1 - RPS / RPS_reference``, elementwise over broadcastable inputs.

    Note:
        Direction: HIGHER (1.0 = perfect; 0.0 = no better than the reference).
        Range: (-inf, 1].

    Args:
        rps: Ranked probability score of the forecast.
        rps_reference: Ranked probability score of the reference, for example
            climatology.

    Returns:
        Skill score with the broadcast shape of the inputs.
    """
    return 1.0 - jnp.asarray(rps) / jnp.asarray(rps_reference)
