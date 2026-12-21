"""Shared ensemble CRPS kernel with ``O(N * M log M)`` time and bounded ``O(min(N, B) * M)`` AD memory.

Houses the per-sample ensemble Continuous Ranked Probability Score shared by:

- :func:`calibrax.metrics.functional.regression.crps` (empirical ``alpha = 0.0``,
  Gneiting & Raftery 2007),
- :func:`calibrax.metrics.functional.forecasting.fair_crps` (fair ``alpha = 1.0``,
  Ferro 2014),
- :func:`calibrax.metrics.functional.forecasting.almost_fair_crps` (interpolated
  ``alpha in [0, 1]``, Lang et al. 2024), and
- :func:`calibrax.metrics.functional.forecasting.threshold_weighted_crps` (chaining
  representation, Allen, Ziegel & Ginsbourger 2024).

Uses the factored adjacent-gap spacing identity (Hersbach 2000; David & Nagaraja 2003;
Laio & Tamea 2007) for the primal spread — strictly non-negative summands with zero
catastrophic cancellation on large-offset fields — paired with a rematerialized
sample-chunked ``O(M log M)`` ``searchsorted`` midrank ``@jax.custom_jvp`` that
preserves exact tie symmetry while bounding reverse-mode HLO temporary memory to
``O(min(N, B) * M)`` for both small and large ensemble sizes ``M``.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from substrax.solver import nan_when_false

from calibrax.metrics._utils import _per_sample_pow2_divisor, substitute_excluded


# Sample chunk size for ``jax.lax.map`` so sorting and ``searchsorted`` temporary
# workspaces stay bounded at ``O(min(N, _CRPS_SAMPLE_CHUNK) * M)`` in both forward
# and reverse-mode XLA allocations.
_CRPS_SAMPLE_CHUNK = 256


def _row_sign_sum_midrank(row: jax.Array) -> jax.Array:
    """Compute exact ``sum_j sign(x_i - x_j)`` for one ensemble row in ``O(M log M)``.

    For a 1D row ``x`` of length ``M`` with sorted order ``s = sort(x)``:
    ``lt_i = searchsorted(s, x_i, side="left") = #{j : x_j < x_i}`` and
    ``le_i = searchsorted(s, x_i, side="right") = #{j : x_j <= x_i}``, so
    ``#{j : x_j < x_i} - #{j : x_j > x_i} = lt_i - (M - le_i) = lt_i + le_i - M``.
    Identical tied members receive identical midrank subgradients (exact ``0`` on
    all-tied ensembles).
    """
    n_members = row.shape[0]
    row_sorted = jnp.sort(row)
    lt = jnp.searchsorted(row_sorted, row, side="left")
    le = jnp.searchsorted(row_sorted, row, side="right")
    return lt + le - jnp.int32(n_members)


@functools.partial(jax.custom_jvp, nondiff_argnums=(3,))
def _per_sample_crps_scaled(
    pred: jax.Array,
    target: jax.Array,
    keep_mask: jax.Array | None,
    alpha: float,
) -> jax.Array:
    """Fused per-sample CRPS with power-of-two rescaling, adjacent-gap spread, and bounded AD memory.

    Evaluates::

        forecast_error = mean_m |pred_m - target|
        spread = sum_{k=1}^{M-1} (k / M) * ((M - k) / (M - 1)) * scale(alpha) * (x_(k) - x_(k-1))

    where ``scale(alpha) = (M - 1 + alpha) / M`` gives ``1 / M^2`` empirical weighting
    at ``alpha = 0.0``, ``1 / (M (M - 1))`` Ferro (2014) fair weighting at ``alpha = 1.0``,
    and Lang et al. (2024) almost-fair CRPS for ``alpha in (0, 1)``. Every summand in
    ``spread`` is non-negative, avoiding catastrophic cancellation on large-offset fields
    and guaranteeing exact ``0.0`` spread on constant ensembles. Optional ``keep_mask``
    sanitization is fused per row inside ``lax.map`` so weighted/masked calls never
    materialize full ``(N, M)`` sanitized prediction or gradient buffers.

    Args:
        pred: Ensemble predictions of shape ``(n_samples, n_members)`` in working floating dtype.
        target: Observed targets of shape ``(n_samples,)`` in the same dtype.
        keep_mask: Optional boolean keep mask of shape ``(n_samples,)`` from
            :func:`calibrax.metrics._utils.sample_keep_mask`.
        alpha: Fairness interpolation weight in ``[0.0, 1.0]``.

    Returns:
        Per-sample CRPS array of shape ``(n_samples,)``.
    """
    dtype = pred.dtype
    n_samples, n_members = pred.shape
    if n_samples == 0:
        return jnp.empty((0,), dtype=dtype)
    k = jnp.arange(1, n_members, dtype=dtype)
    m_f = jnp.asarray(float(n_members), dtype=dtype)
    m_minus_1 = jnp.asarray(float(n_members - 1), dtype=dtype)
    scale = jnp.asarray((float(n_members - 1) + float(alpha)) / float(n_members), dtype=dtype)
    gap_weights = (k / m_f) * ((m_f - k) / m_minus_1) * scale

    def _score_row(row: jax.Array, tgt: jax.Array) -> jax.Array:
        div = _per_sample_pow2_divisor(row[None, :], tgt[None])[0]
        row_s = row / div
        tgt_s = tgt / div
        forecast_error = jnp.mean(jnp.abs(row_s - tgt_s))
        sorted_row_s = jnp.sort(row_s)
        gaps = jnp.diff(sorted_row_s)
        spread = jnp.sum(gaps * gap_weights)
        return div * (forecast_error - spread)

    batch_size = min(n_samples, _CRPS_SAMPLE_CHUNK)
    if keep_mask is None:
        return jax.lax.map(
            lambda args: _score_row(args[0], args[1]),
            (pred, target),
            batch_size=batch_size,
        )

    def _masked_row(args: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        row, tgt, keep = args
        return _score_row(substitute_excluded(row, keep), substitute_excluded(tgt, keep))

    return jax.lax.map(_masked_row, (pred, target, keep_mask), batch_size=batch_size)


@_per_sample_crps_scaled.defjvp
def _per_sample_crps_scaled_jvp(
    alpha: float,
    primals: tuple[jax.Array, jax.Array, jax.Array | None],
    tangents: tuple[jax.Array, jax.Array, jax.Array | None],
) -> tuple[jax.Array, jax.Array]:
    """Evaluate primal and exact ``O(N * M log M)`` tie-symmetric subgradient JVP.

    Wraps the per-row linear tangent kernel in ``jax.checkpoint`` inside
    ``jax.lax.map`` so reverse-mode transposition recomputes per-chunk ranks from
    the input ``pred`` without materializing full ``(N, M)`` residual tapes.

    Args:
        alpha: Static fairness interpolation weight in ``[0.0, 1.0]``.
        primals: Tuple ``(pred, target, keep_mask)``.
        tangents: Tuple ``(t_pred, t_target, t_keep_mask)``.

    Returns:
        Pair ``(primal, tangent)`` each of shape ``(n_samples,)``.
    """
    pred, target, keep_mask = primals
    t_pred, t_target, _ = tangents
    dtype = pred.dtype
    n_samples, n_members = pred.shape
    primal = _per_sample_crps_scaled(pred, target, keep_mask, alpha)
    if n_samples == 0:
        return primal, jnp.empty((0,), dtype=dtype)

    one = jnp.ones((), dtype=dtype)
    m_f = jnp.asarray(float(n_members), dtype=dtype)
    m_minus_1 = jnp.asarray(float(n_members - 1), dtype=dtype)
    scale = jnp.asarray((float(n_members - 1) + float(alpha)) / float(n_members), dtype=dtype)

    def _row_tangent(
        row: jax.Array, tgt: jax.Array, t_row: jax.Array, t_tgt: jax.Array
    ) -> jax.Array:
        fe_valid = ~(jnp.isnan(row) | jnp.isnan(tgt))
        fe_subgrad = nan_when_false(fe_valid, jnp.where(row >= tgt, one, -one))
        row_has_nan = jnp.any(jnp.isnan(row))
        # Factor by (M - 1) before scaling by scale / M so large M never overflows int32/float32.
        raw_sign_sum = _row_sign_sum_midrank(row).astype(dtype)
        spread_coeff = nan_when_false(~row_has_nan, (raw_sign_sum / m_minus_1) * (scale / m_f))
        pred_coeff = fe_subgrad / m_f - spread_coeff
        tgt_coeff = -jnp.mean(fe_subgrad)
        return jnp.sum(t_row * pred_coeff) + t_tgt * tgt_coeff

    batch_size = min(n_samples, _CRPS_SAMPLE_CHUNK)
    if keep_mask is None:

        @jax.checkpoint
        def _per_row_jvp(
            args: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> jax.Array:
            return _row_tangent(*args)

        tangent = jax.lax.map(_per_row_jvp, (pred, target, t_pred, t_target), batch_size=batch_size)
        return primal, tangent

    @jax.checkpoint
    def _masked_row_jvp(
        args: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
        row, tgt, t_row, t_tgt, keep = args
        safe_row = substitute_excluded(row, keep)
        safe_tgt = substitute_excluded(tgt, keep)
        zero_row = jnp.zeros_like(t_row)
        zero_tgt = jnp.zeros_like(t_tgt)
        safe_t_row = jnp.where(keep, t_row, zero_row)
        safe_t_tgt = jnp.where(keep, t_tgt, zero_tgt)
        return _row_tangent(safe_row, safe_tgt, safe_t_row, safe_t_tgt)

    tangent = jax.lax.map(
        _masked_row_jvp,
        (pred, target, t_pred, t_target, keep_mask),
        batch_size=batch_size,
    )
    return primal, tangent


def per_sample_crps(
    pred: jax.Array,
    target: jax.Array,
    *,
    fair: bool = True,
    alpha: float | None = None,
    keep_mask: jax.Array | None = None,
) -> jax.Array:
    """Compute per-sample empirical, fair (Ferro 2014), or almost-fair (Lang et al. 2024) CRPS.

    Args:
        pred: Ensemble array of shape ``(n_samples, n_members)``.
        target: Target vector of shape ``(n_samples,)``.
        fair: Used when ``alpha`` is ``None``: ``True`` selects ``alpha = 1.0`` (Ferro 2014
            fair CRPS), ``False`` selects ``alpha = 0.0`` (empirical CRPS).
        alpha: Optional explicit fairness weight in ``[0.0, 1.0]`` overriding ``fair``.
        keep_mask: Optional boolean per-sample keep mask from
            :func:`calibrax.metrics._utils.sample_keep_mask` to fuse sanitization
            inside the chunked kernel without extra ``(N, M)`` allocations.

    Returns:
        Per-sample CRPS array of shape ``(n_samples,)``.
    """
    resolved_alpha = (1.0 if fair else 0.0) if alpha is None else float(alpha)
    return _per_sample_crps_scaled(pred, target, keep_mask, resolved_alpha)
