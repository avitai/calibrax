r"""Unbalanced entropic Optimal Transport (KL-relaxed Sinkhorn) with implicit differentiation.

Implements log-domain Unbalanced Sinkhorn (Chizat et al. 2018; Séjourné et al. 2019)
for non-negative measures with arbitrary (possibly unequal) total masses:

.. math::

    \operatorname{UOT}_{\varepsilon, \rho_a, \rho_b}(\mu, \nu)
    = \min_{P \ge 0} \langle C, P \rangle
      + \varepsilon \operatorname{KL}(P \| \mu \otimes \nu)
      + \rho_a \operatorname{KL}(P \mathbf{1} \| \mu)
      + \rho_b \operatorname{KL}(P^\top \mathbf{1} \| \nu),

and the symmetric, positive, debiased Unbalanced Sinkhorn Divergence
(Séjourné et al. 2019, Definition 1 & Theorem 1):

.. math::

    S_{\varepsilon, \rho}(\mu, \nu)
    = \operatorname{UOT}_{\varepsilon, \rho}(\mu, \nu)
      - \tfrac{1}{2} \operatorname{UOT}_{\varepsilon, \rho}(\mu, \mu)
      - \tfrac{1}{2} \operatorname{UOT}_{\varepsilon, \rho}(\nu, \nu)
      + \tfrac{\varepsilon}{2} \left( \sum_i \mu_i - \sum_j \nu_j \right)^2.

Forward solves run entirely in the log domain with zero external OT dependencies;
:func:`unbalanced_sinkhorn_plan` differentiates via strictly SPD Schur-complement
implicit differentiation, while :func:`unbalanced_sinkhorn_divergence` differentiates
via the exact dual envelope theorem.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
from jax import lax
from jax.typing import ArrayLike
from substrax.math import working_float_dtype
from substrax.solver import guard_unconverged_tangents, nan_when_false, Status
from substrax.validation import validate_positive_int

from calibrax.core._validation import validate_scalar_bound


_UOT_CHECK_STRIDE: int = 10
_UOT_IN_PROGRESS: int = -1


def _uot_half_update(
    dual_in: jax.Array,
    cost: jax.Array,
    log_in: jax.Array,
    *,
    safe_eps: jax.Array,
    tau: jax.Array,
    active_in: jax.Array,
    active_out: jax.Array,
    reduce_cols: bool,
) -> jax.Array:
    """Compute one masked log-domain unbalanced Sinkhorn dual update."""
    dtype = cost.dtype
    zero = jnp.zeros((), dtype=dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    any_in = jnp.any(active_in)
    if reduce_cols:
        terms = jnp.where(
            active_in[None, :],
            log_in[None, :] + (dual_in[None, :] - cost) / safe_eps,
            neg_inf,
        )
        raw = -tau * safe_eps * jax.nn.logsumexp(jnp.where(any_in, terms, zero), axis=1)
    else:
        terms = jnp.where(
            active_in[:, None],
            log_in[:, None] + (dual_in[:, None] - cost) / safe_eps,
            neg_inf,
        )
        raw = -tau * safe_eps * jax.nn.logsumexp(jnp.where(any_in, terms, zero), axis=0)
    return jnp.where(active_out & any_in, raw, zero)


def _uot_plan_from_potentials(
    f_in: jax.Array,
    g_in: jax.Array,
    cost: jax.Array,
    log_mu: jax.Array,
    log_nu: jax.Array,
    *,
    safe_eps: jax.Array,
    active_row: jax.Array,
    active_col: jax.Array,
) -> jax.Array:
    """Materialize the unbalanced transport coupling ``P_{ij}`` from dual potentials."""
    zero = jnp.zeros((), dtype=cost.dtype)
    active = active_row[:, None] & active_col[None, :]
    log_p = log_mu[:, None] + log_nu[None, :] + (f_in[:, None] + g_in[None, :] - cost) / safe_eps
    safe_log_p = jnp.where(active, log_p, zero)
    return jnp.where(active, jnp.exp(safe_log_p), zero)


def _uot_solve_potentials(
    cost: jax.Array,
    mu: jax.Array,
    nu: jax.Array,
    *,
    epsilon: jax.Array,
    rho_a: jax.Array,
    rho_b: jax.Array,
    max_iter: int,
    threshold: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Solve unbalanced entropic OT dual potentials ``(f, g)``, coupling ``P``, and status."""
    dtype = cost.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)

    params_valid = (
        jnp.all(jnp.isfinite(mu))
        & jnp.all(jnp.isfinite(nu))
        & jnp.all(mu >= zero)
        & jnp.all(nu >= zero)
        & jnp.isfinite(epsilon)
        & (epsilon > zero)
        & jnp.isfinite(rho_a)
        & (rho_a > zero)
        & jnp.isfinite(rho_b)
        & (rho_b > zero)
    )
    safe_eps = jnp.where(params_valid, epsilon, one)
    safe_ra = jnp.where(params_valid, rho_a, one)
    safe_rb = jnp.where(params_valid, rho_b, one)
    safe_mu = jnp.where(params_valid, mu, zero)
    safe_nu = jnp.where(params_valid, nu, zero)

    active_row = (safe_mu > zero) & params_valid
    active_col = (safe_nu > zero) & params_valid
    has_both = jnp.any(active_row) & jnp.any(active_col)
    active_cost_ok = jnp.all(
        jnp.where(active_row[:, None] & active_col[None, :], jnp.isfinite(cost), True)
    )
    valid = params_valid & active_cost_ok
    safe_cost = jnp.where(active_row[:, None] & active_col[None, :] & valid, cost, zero)

    log_mu = jnp.where(active_row, jnp.log(jnp.where(active_row, safe_mu, one)), zero)
    log_nu = jnp.where(active_col, jnp.log(jnp.where(active_col, safe_nu, one)), zero)
    tau_a = safe_ra / (safe_ra + safe_eps)
    tau_b = safe_rb / (safe_rb + safe_eps)
    tol_arr = jnp.asarray(threshold, dtype=dtype)

    f0 = jnp.zeros(cost.shape[0], dtype=dtype)
    g0 = jnp.zeros(cost.shape[1], dtype=dtype)
    init_status = jnp.where(
        ~valid,
        jnp.int32(int(Status.NONFINITE)),
        jnp.where(
            has_both,
            jnp.int32(_UOT_IN_PROGRESS),
            jnp.int32(int(Status.SUCCESS)),
        ),
    )

    def _cond(state: tuple[jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        _f, _g, step, status = state
        return (status == jnp.int32(_UOT_IN_PROGRESS)) & (step < jnp.int32(max_iter))

    def _body(
        state: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        f_curr, g_curr, step, _status = state
        f_next = _uot_half_update(
            g_curr,
            safe_cost,
            log_nu,
            safe_eps=safe_eps,
            tau=tau_a,
            active_in=active_col,
            active_out=active_row,
            reduce_cols=True,
        )
        g_next = _uot_half_update(
            f_next,
            safe_cost,
            log_mu,
            safe_eps=safe_eps,
            tau=tau_b,
            active_in=active_row,
            active_out=active_col,
            reduce_cols=False,
        )
        step_next = step + jnp.int32(1)
        at_limit = step_next >= jnp.int32(max_iter)
        should_check = ((step_next % jnp.int32(_UOT_CHECK_STRIDE)) == jnp.int32(0)) | at_limit
        finite_ok = jnp.all(jnp.isfinite(f_next)) & jnp.all(jnp.isfinite(g_next))
        delta = jnp.maximum(
            jnp.max(jnp.abs(f_next - f_curr)),
            jnp.max(jnp.abs(g_next - g_curr)),
        )
        scale_ref = jnp.maximum(
            one,
            jnp.maximum(jnp.max(jnp.abs(f_next)), jnp.max(jnp.abs(g_next))),
        )
        converged = delta <= tol_arr * scale_ref
        status_check = jnp.where(
            ~finite_ok,
            jnp.int32(int(Status.NONFINITE)),
            jnp.where(
                converged,
                jnp.int32(int(Status.SUCCESS)),
                jnp.where(
                    at_limit,
                    jnp.int32(int(Status.MAX_ITERS)),
                    jnp.int32(_UOT_IN_PROGRESS),
                ),
            ),
        )
        status_next = jnp.where(should_check, status_check, jnp.int32(_UOT_IN_PROGRESS))
        return f_next, g_next, step_next, status_next

    f_star, g_star, _steps, status = lax.while_loop(
        _cond, _body, (f0, g0, jnp.int32(0), init_status)
    )
    plan = _uot_plan_from_potentials(
        f_star,
        g_star,
        safe_cost,
        log_mu,
        log_nu,
        safe_eps=safe_eps,
        active_row=active_row & valid,
        active_col=active_col & valid,
    )
    f_out = nan_when_false(valid, f_star)
    g_out = nan_when_false(valid, g_star)
    p_out = nan_when_false(valid, plan)
    return f_out, g_out, p_out, status


def _uot_schur_solve(
    plan: jax.Array,
    rhs_f: jax.Array,
    rhs_g: jax.Array,
    *,
    alpha_a: jax.Array,
    alpha_b: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Solve strictly SPD unbalanced Sinkhorn implicit linear system via Schur complement.

    Solves:
        ``alpha_a * diag(a) @ df + P @ dg = rhs_f``
        ``P^T @ df + alpha_b * diag(b) @ dg = rhs_g``
    where ``a = P @ 1``, ``b = P^T @ 1``, ``alpha_a = 1 + eps / rho_a > 1``, and
    ``alpha_b = 1 + eps / rho_b > 1``.
    """
    dtype = plan.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    n_rows, n_cols = plan.shape
    a_marg = jnp.sum(plan, axis=1)
    b_marg = jnp.sum(plan, axis=0)
    act_a = a_marg > zero
    act_b = b_marg > zero
    safe_a = jnp.where(act_a, a_marg, one)
    safe_b = jnp.where(act_b, b_marg, one)
    inv_ab_b = jnp.where(act_b, one / (alpha_b * safe_b), zero)
    inv_aa_a = jnp.where(act_a, one / (alpha_a * safe_a), zero)

    highest = lax.Precision.HIGHEST
    if n_rows <= n_cols:
        schur = jnp.diag(jnp.where(act_a, alpha_a * a_marg, one)) - jnp.matmul(
            plan * inv_ab_b[None, :], plan.T, precision=highest
        )
        schur = jnp.where(act_a[:, None] & act_a[None, :], schur, jnp.eye(n_rows, dtype=dtype))
        rhs = jnp.where(act_a, rhs_f - jnp.matmul(plan, inv_ab_b * rhs_g, precision=highest), zero)
        chol = jsp_linalg.cho_factor(schur, lower=True)
        df = jnp.where(act_a, jsp_linalg.cho_solve(chol, rhs), zero)
        dg = jnp.where(act_b, inv_ab_b * (rhs_g - jnp.matmul(plan.T, df, precision=highest)), zero)
        return df, dg

    schur = jnp.diag(jnp.where(act_b, alpha_b * b_marg, one)) - jnp.matmul(
        plan.T * inv_aa_a[None, :], plan, precision=highest
    )
    schur = jnp.where(act_b[:, None] & act_b[None, :], schur, jnp.eye(n_cols, dtype=dtype))
    rhs = jnp.where(act_b, rhs_g - jnp.matmul(plan.T, inv_aa_a * rhs_f, precision=highest), zero)
    chol = jsp_linalg.cho_factor(schur, lower=True)
    dg = jnp.where(act_b, jsp_linalg.cho_solve(chol, rhs), zero)
    df = jnp.where(act_a, inv_aa_a * (rhs_f - jnp.matmul(plan, dg, precision=highest)), zero)
    return df, dg


def _uot_plan_implicit(
    cost: jax.Array,
    mu: jax.Array,
    nu: jax.Array,
    epsilon: jax.Array,
    rho_a: jax.Array,
    rho_b: jax.Array,
    *,
    max_iter: int,
    threshold: float,
) -> jax.Array:
    """Compute unbalanced Sinkhorn transport plan with exact Schur-complement implicit JVP."""

    @jax.custom_jvp
    def _core(
        c_in: jax.Array,
        mu_in: jax.Array,
        nu_in: jax.Array,
        eps_in: jax.Array,
        ra_in: jax.Array,
        rb_in: jax.Array,
    ) -> jax.Array:
        _f, _g, plan, status = _uot_solve_potentials(
            c_in,
            mu_in,
            nu_in,
            epsilon=eps_in,
            rho_a=ra_in,
            rho_b=rb_in,
            max_iter=max_iter,
            threshold=threshold,
        )
        ok = (status == jnp.int32(int(Status.SUCCESS))) & jnp.all(jnp.isfinite(plan))
        return nan_when_false(ok, plan)

    @_core.defjvp
    def _core_jvp(
        primals: tuple[jax.Array, ...],
        tangents: tuple[jax.Array, ...],
    ) -> tuple[jax.Array, jax.Array]:
        c_in, mu_in, nu_in, eps_in, ra_in, rb_in = primals
        dc, dmu, dnu, deps, dra, drb = tangents
        dtype = c_in.dtype
        zero = jnp.zeros((), dtype=dtype)
        one = jnp.ones((), dtype=dtype)

        f_star, g_star, plan, status = _uot_solve_potentials(
            c_in,
            mu_in,
            nu_in,
            epsilon=eps_in,
            rho_a=ra_in,
            rho_b=rb_in,
            max_iter=max_iter,
            threshold=threshold,
        )
        ok = (status == jnp.int32(int(Status.SUCCESS))) & jnp.all(jnp.isfinite(plan))
        safe_p = jnp.where(ok, plan, zero)
        safe_f = jnp.where(ok, f_star, zero)
        safe_g = jnp.where(ok, g_star, zero)
        safe_eps = jnp.where(ok & (eps_in > zero), eps_in, one)
        safe_ra = jnp.where(ok & (ra_in > zero), ra_in, one)
        safe_rb = jnp.where(ok & (rb_in > zero), rb_in, one)

        act_mu = mu_in > zero
        act_nu = nu_in > zero
        dlog_mu = jnp.where(act_mu, dmu / jnp.where(act_mu, mu_in, one), zero)
        dlog_nu = jnp.where(act_nu, dnu / jnp.where(act_nu, nu_in, one), zero)

        a_marg = jnp.sum(safe_p, axis=1)
        b_marg = jnp.sum(safe_p, axis=0)
        z_mat = (safe_f[:, None] + safe_g[None, :] - c_in) / safe_eps
        safe_z = jnp.where(safe_p > zero, z_mat, zero)

        # Differentiate log(P 1 / mu) = -f / rho_a and log(P^T 1 / nu) = -g / rho_b:
        # (1 + eps/rho_a) a_i df_i + (P dg)_i = (P dC)_i - eps (P dlog_nu)_i
        #     + (P z)_i deps + (eps a_i f_i / rho_a^2) dra
        highest = lax.Precision.HIGHEST
        rhs_f = (
            jnp.sum(safe_p * dc, axis=1)
            - safe_eps * jnp.matmul(safe_p, dlog_nu, precision=highest)
            + jnp.sum(safe_p * safe_z, axis=1) * deps
            + (safe_eps * a_marg * safe_f / (safe_ra * safe_ra)) * dra
        )
        rhs_g = (
            jnp.sum(safe_p * dc, axis=0)
            - safe_eps * jnp.matmul(safe_p.T, dlog_mu, precision=highest)
            + jnp.sum(safe_p * safe_z, axis=0) * deps
            + (safe_eps * b_marg * safe_g / (safe_rb * safe_rb)) * drb
        )
        df, dg = _uot_schur_solve(
            safe_p,
            rhs_f,
            rhs_g,
            alpha_a=one + safe_eps / safe_ra,
            alpha_b=one + safe_eps / safe_rb,
        )
        d_plan = safe_p * (
            dlog_mu[:, None]
            + dlog_nu[None, :]
            + (df[:, None] + dg[None, :] - dc) / safe_eps
            - safe_z * (deps / safe_eps)
        )
        # Keep the refusal branch strictly linear in all input tangents and scale by primal
        # NaN when ~ok so both forward-mode (jacfwd) and reverse-mode (grad) poison to NaN.
        d_fallback = dc + dmu[:, None] + dnu[None, :] + deps + dra + drb
        nan_scale = nan_when_false(ok, one)
        return nan_when_false(ok, plan), nan_scale * jnp.where(ok, d_plan, d_fallback)

    return _core(cost, mu, nu, epsilon, rho_a, rho_b)


def _uot_dual_core(
    cost: jax.Array,
    mu: jax.Array,
    nu: jax.Array,
    *,
    epsilon: jax.Array,
    rho_a: jax.Array,
    rho_b: jax.Array,
    max_iter: int,
    threshold: float,
) -> jax.Array:
    """Evaluate cancellation-free unbalanced OT dual core at stop-gradient potentials.

    Omits the linear and bilinear mass terms ``rho_a * sum(mu) + rho_b * sum(nu) +
    epsilon * sum(mu) * sum(nu)``, which cancel identically in the debiased Unbalanced
    Sinkhorn Divergence ``UOT(mu, nu) - 0.5 * UOT(mu, mu) - 0.5 * UOT(nu, nu) +
    0.5 * epsilon * (sum(mu) - sum(nu))^2`` (Séjourné et al. 2019, Theorem 1).
    Avoiding those O(mass^2) terms eliminates catastrophic cancellation in both values
    and envelope-theorem gradients when measures are close or have large total mass.
    """
    dtype = cost.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    f_star, g_star, _plan, status = lax.stop_gradient(
        _uot_solve_potentials(
            cost,
            mu,
            nu,
            epsilon=epsilon,
            rho_a=rho_a,
            rho_b=rho_b,
            max_iter=max_iter,
            threshold=threshold,
        )
    )
    ok = (
        (status == jnp.int32(int(Status.SUCCESS)))
        & jnp.all(jnp.isfinite(f_star))
        & jnp.all(jnp.isfinite(g_star))
    )
    safe_f = jnp.where(ok, f_star, zero)
    safe_g = jnp.where(ok, g_star, zero)
    safe_eps = jnp.where(ok & (epsilon > zero), epsilon, one)
    safe_ra = jnp.where(ok & (rho_a > zero), rho_a, one)
    safe_rb = jnp.where(ok & (rho_b > zero), rho_b, one)

    act_r = (mu > zero) & ok
    act_c = (nu > zero) & ok
    has_both = jnp.any(act_r) & jnp.any(act_c)
    r_mask = act_r & has_both
    c_mask = act_c & has_both
    term_a = -safe_ra * jnp.sum(
        jnp.where(r_mask, mu * jnp.exp(jnp.where(r_mask, -safe_f / safe_ra, zero)), zero)
    )
    term_b = -safe_rb * jnp.sum(
        jnp.where(c_mask, nu * jnp.exp(jnp.where(c_mask, -safe_g / safe_rb, zero)), zero)
    )
    act_pair = (act_r[:, None] & act_c[None, :]) & has_both
    arg = jnp.where(act_pair, (safe_f[:, None] + safe_g[None, :] - cost) / safe_eps, zero)
    term_c = -safe_eps * jnp.sum(
        jnp.where(act_pair, mu[:, None] * nu[None, :] * jnp.exp(arg), zero)
    )
    core_val = term_a + term_b + term_c
    fallback_linear = jnp.sum(cost) + jnp.sum(mu) + jnp.sum(nu) + epsilon + rho_a + rho_b
    primal_out = lax.stop_gradient(nan_when_false(ok, core_val))
    tangent_carrier = jnp.where(ok, core_val, fallback_linear)
    return primal_out + (
        guard_unconverged_tangents(tangent_carrier, ok) - lax.stop_gradient(tangent_carrier)
    )


_MATRIX_NDIM = 2


def _unbalanced_sinkhorn_cost_divergence(  # noqa: PLR0913
    cost_xy: jax.Array,
    cost_xx: jax.Array,
    cost_yy: jax.Array,
    mu: jax.Array,
    nu: jax.Array,
    *,
    epsilon: jax.Array,
    rho: jax.Array,
    max_iter: int,
    threshold: float,
) -> jax.Array:
    """Compute symmetric debiased Unbalanced Sinkhorn Divergence from cost matrices."""
    dtype = cost_xy.dtype
    half = jnp.asarray(0.5, dtype=dtype)
    uot_xy = _uot_dual_core(
        cost_xy,
        mu,
        nu,
        epsilon=epsilon,
        rho_a=rho,
        rho_b=rho,
        max_iter=max_iter,
        threshold=threshold,
    )
    uot_xx = _uot_dual_core(
        cost_xx,
        mu,
        mu,
        epsilon=epsilon,
        rho_a=rho,
        rho_b=rho,
        max_iter=max_iter,
        threshold=threshold,
    )
    uot_yy = _uot_dual_core(
        cost_yy,
        nu,
        nu,
        epsilon=epsilon,
        rho_a=rho,
        rho_b=rho,
        max_iter=max_iter,
        threshold=threshold,
    )
    return uot_xy - half * (uot_xx + uot_yy)


def _validate_positive_uot_scalar(name: str, val: ArrayLike) -> jax.Array:
    """Validate one scalar UOT hyperparameter and return its raw JAX array."""
    _, arr = validate_scalar_bound(
        val, name=name, lower=0.0, inclusive=(False, True), require_finite=True, allow_traced=True
    )
    return arr


def _validate_uot_hyperparams(
    *,
    epsilon: ArrayLike,
    rho: ArrayLike,
    rho_a: ArrayLike | None,
    rho_b: ArrayLike | None,
    max_iter: int,
    threshold: float,
) -> tuple[jax.Array, jax.Array, jax.Array, int]:
    """Validate scalar hyperparameters and return ``(eps, rho_a, rho_b, valid_max_iter)``."""
    valid_max_iter = validate_positive_int(max_iter, "max_iter")
    if not (math.isfinite(threshold) and threshold >= 0.0):
        raise ValueError(f"threshold must be finite and >= 0, got {threshold!r}")
    ra_in = rho if rho_a is None else rho_a
    rb_in = rho if rho_b is None else rho_b
    return (
        _validate_positive_uot_scalar("epsilon", epsilon),
        _validate_positive_uot_scalar("rho_a", ra_in),
        _validate_positive_uot_scalar("rho_b", rb_in),
        valid_max_iter,
    )


def _resolve_uot_dtype(*arrays: jax.Array | None) -> jnp.dtype:
    """Promote all present UOT input arrays to a common floating dtype at least ``float32``."""
    present = [arr for arr in arrays if arr is not None]
    return working_float_dtype(*present)


def unbalanced_sinkhorn_plan(  # noqa: DOC502, DOC503, PLR0913
    cost: ArrayLike,
    *,
    mu: ArrayLike | None = None,
    nu: ArrayLike | None = None,
    epsilon: ArrayLike = 0.05,
    rho: ArrayLike = 1.0,
    rho_a: ArrayLike | None = None,
    rho_b: ArrayLike | None = None,
    max_iter: int = 500,
    threshold: float = 1e-4,
) -> jax.Array:
    """Compute the KL-relaxed unbalanced entropic optimal transport coupling.

    Accepts 2D ``(n, m)`` or batched 3D ``(batch, n, m)`` cost matrices and arbitrary
    non-negative marginals ``mu``, ``nu`` (which need not sum to the same total mass).
    Differentiates cleanly via strictly SPD Schur-complement implicit differentiation.

    Args:
        cost: Pairwise cost matrix of shape ``(n, m)`` or ``(batch, n, m)``.
        mu: Optional non-negative row weights of shape ``(n,)`` or ``(batch, n)``.
            Defaults to uniform ``1 / n``.
        nu: Optional non-negative column weights of shape ``(m,)`` or ``(batch, m)``.
            Defaults to uniform ``1 / m``.
        epsilon: Positive entropic regularization strength.
        rho: Default symmetric KL marginal relaxation weight ``rho_a = rho_b = rho``.
        rho_a: Optional row KL relaxation weight overriding ``rho``.
        rho_b: Optional column KL relaxation weight overriding ``rho``.
        max_iter: Maximum log-domain Sinkhorn iterations.
        threshold: Relative dual-potential infinity-norm stopping tolerance.

    Returns:
        Transport coupling of shape ``cost.shape`` and matching floating dtype.

    Raises:
        TypeError: If scalar hyperparameters are non-numeric or boolean.
        ValueError: If ``cost`` is not 2D/3D, has empty axes, marginal shapes disagree,
            or concrete hyperparameters are invalid.
    """
    eps_raw, ra_raw, rb_raw, valid_max_iter = _validate_uot_hyperparams(
        epsilon=epsilon,
        rho=rho,
        rho_a=rho_a,
        rho_b=rho_b,
        max_iter=max_iter,
        threshold=threshold,
    )
    raw_cost = jnp.asarray(cost)
    if raw_cost.ndim not in (2, 3):
        raise ValueError(f"cost must be 2D (n, m) or 3D (batch, n, m), got shape {raw_cost.shape}")
    n_rows, n_cols = raw_cost.shape[-2], raw_cost.shape[-1]
    if n_rows == 0 or n_cols == 0:
        raise ValueError(f"cost axes must be non-empty, got shape {raw_cost.shape}")
    raw_mu = None if mu is None else jnp.asarray(mu)
    raw_nu = None if nu is None else jnp.asarray(nu)
    dtype = _resolve_uot_dtype(raw_cost, raw_mu, raw_nu, eps_raw, ra_raw, rb_raw)
    cost_arr = raw_cost.astype(dtype)
    eps_arr = eps_raw.astype(dtype)
    ra_arr = ra_raw.astype(dtype)
    rb_arr = rb_raw.astype(dtype)

    if cost_arr.ndim == _MATRIX_NDIM:
        mu_arr = _prepare_marginal_weights(raw_mu, n_rows, dtype, "mu")
        nu_arr = _prepare_marginal_weights(raw_nu, n_cols, dtype, "nu")
        return _uot_plan_implicit(
            cost_arr,
            mu_arr,
            nu_arr,
            eps_arr,
            ra_arr,
            rb_arr,
            max_iter=valid_max_iter,
            threshold=threshold,
        )

    batch = cost_arr.shape[0]
    mu_arr = (
        jnp.full((batch, n_rows), jnp.asarray(1.0 / n_rows, dtype=dtype), dtype=dtype)
        if raw_mu is None
        else jnp.broadcast_to(raw_mu.astype(dtype), (batch, n_rows))
    )
    nu_arr = (
        jnp.full((batch, n_cols), jnp.asarray(1.0 / n_cols, dtype=dtype), dtype=dtype)
        if raw_nu is None
        else jnp.broadcast_to(raw_nu.astype(dtype), (batch, n_cols))
    )
    return jax.vmap(
        lambda c_i, m_i, n_i: _uot_plan_implicit(
            c_i, m_i, n_i, eps_arr, ra_arr, rb_arr, max_iter=valid_max_iter, threshold=threshold
        )
    )(cost_arr, mu_arr, nu_arr)


def _prepare_point_cloud_pair(
    x: ArrayLike,
    y: ArrayLike,
    *extra: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jnp.dtype]:
    """Promote point clouds ``(x, y)`` symmetrically to matching 2D floating arrays."""
    raw_x = jnp.atleast_1d(jnp.asarray(x))
    raw_y = jnp.atleast_1d(jnp.asarray(y))
    dtype = _resolve_uot_dtype(raw_x, raw_y, *extra)
    x_arr = raw_x.astype(dtype)
    y_arr = raw_y.astype(dtype)
    x_2d = x_arr[:, None] if x_arr.ndim == 1 else x_arr
    y_2d = y_arr[:, None] if y_arr.ndim == 1 else y_arr
    if x_2d.ndim != _MATRIX_NDIM or y_2d.ndim != _MATRIX_NDIM or x_2d.shape[1] != y_2d.shape[1]:
        raise ValueError(
            f"x and y must be 1D/2D with matching feature dim, got {x_2d.shape} and {y_2d.shape}"
        )
    if x_2d.shape[0] == 0 or y_2d.shape[0] == 0:
        raise ValueError(
            f"x and y must contain at least one point, got {x_2d.shape} and {y_2d.shape}"
        )
    return x_2d, y_2d, dtype


def _prepare_marginal_weights(
    weights: ArrayLike | None,
    size: int,
    dtype: jnp.dtype,
    name: str,
) -> jax.Array:
    """Resolve optional 1D marginal weights, defaulting to uniform ``1 / size``."""
    arr = (
        jnp.full((size,), jnp.asarray(1.0 / size, dtype=dtype), dtype=dtype)
        if weights is None
        else jnp.asarray(weights, dtype=dtype)
    )
    if arr.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {arr.shape}")
    return arr


def unbalanced_sinkhorn_divergence(  # noqa: DOC502, DOC503
    x: ArrayLike,
    y: ArrayLike,
    *,
    mu: ArrayLike | None = None,
    nu: ArrayLike | None = None,
    regularization: ArrayLike = 0.1,
    rho: ArrayLike = 1.0,
    max_iter: int = 500,
    threshold: float = 1e-4,
) -> jax.Array:
    """Debiased Unbalanced Sinkhorn Divergence between weighted point clouds (Séjourné et al. 2019).

    Computes the symmetric, non-negative, convex divergence under squared Euclidean cost
    ``0.5 * ||x_i - y_j||_2^2`` with KL marginal relaxation ``rho`` and exact dual-envelope
    differentiation.

    Note:
        Direction: LOWER (0.0 = identical weighted point clouds).
        Range: [0, inf).
        Symmetric. Differentiable.
        Debiased: ``S(x, x) = 0``.

    Args:
        x: First point cloud of shape ``(n,)`` or ``(n, d)``.
        y: Second point cloud of shape ``(m,)`` or ``(m, d)``.
        mu: Optional non-negative weights of shape ``(n,)`` (defaults to uniform ``1 / n``).
        nu: Optional non-negative weights of shape ``(m,)`` (defaults to uniform ``1 / m``).
        regularization: Positive entropic regularization strength ``epsilon``.
        rho: Positive KL marginal relaxation weight.
        max_iter: Maximum log-domain Sinkhorn iterations per problem.
        threshold: Relative dual-potential infinity-norm stopping tolerance.

    Returns:
        Unbalanced Sinkhorn divergence as a scalar floating-point array.

    Raises:
        TypeError: If ``regularization`` or ``rho`` is non-numeric or boolean.
        ValueError: If feature dimensions or weight shapes mismatch, or concrete
            hyperparameters are invalid.
    """
    eps_raw, rho_raw, _, valid_max_iter = _validate_uot_hyperparams(
        epsilon=regularization,
        rho=rho,
        rho_a=None,
        rho_b=None,
        max_iter=max_iter,
        threshold=threshold,
    )
    raw_mu = None if mu is None else jnp.asarray(mu)
    raw_nu = None if nu is None else jnp.asarray(nu)
    x_arr, y_arr, dtype = _prepare_point_cloud_pair(x, y, raw_mu, raw_nu, eps_raw, rho_raw)
    mu_arr = _prepare_marginal_weights(raw_mu, x_arr.shape[0], dtype, "mu")
    nu_arr = _prepare_marginal_weights(raw_nu, y_arr.shape[0], dtype, "nu")

    half = jnp.asarray(0.5, dtype=dtype)
    cost_xy = half * jnp.sum(jnp.square(x_arr[:, None, :] - y_arr[None, :, :]), axis=-1)
    cost_xx = half * jnp.sum(jnp.square(x_arr[:, None, :] - x_arr[None, :, :]), axis=-1)
    cost_yy = half * jnp.sum(jnp.square(y_arr[:, None, :] - y_arr[None, :, :]), axis=-1)
    return _unbalanced_sinkhorn_cost_divergence(
        cost_xy,
        cost_xx,
        cost_yy,
        mu_arr,
        nu_arr,
        epsilon=eps_raw.astype(dtype),
        rho=rho_raw.astype(dtype),
        max_iter=valid_max_iter,
        threshold=threshold,
    )


__all__ = [
    "_unbalanced_sinkhorn_cost_divergence",
    "unbalanced_sinkhorn_divergence",
    "unbalanced_sinkhorn_plan",
]
