"""Statistical divergence functions between probability distributions.

Pure functions for measuring dissimilarity between distributions. Divergences
are generally asymmetric (Finslerian in nature), distinguishing them from
true distance metrics. This module covers f-divergences (KL, JS, Hellinger,
chi-squared, Renyi, TV), optimal transport metrics (Wasserstein, Sinkhorn,
sliced Wasserstein), kernel-based metrics (MMD), and Bregman divergences.

Includes 15 functions: kl_divergence, js_divergence, wasserstein_1d, mmd,
total_variation, reverse_kl_divergence, hellinger_distance,
chi_squared_divergence, renyi_divergence, f_divergence,
sinkhorn_divergence, unbalanced_sinkhorn_plan, unbalanced_sinkhorn_divergence,
sliced_wasserstein, bregman_divergence.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import cast, NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg as _cg
from jax.typing import ArrayLike
from substrax.math import pow2_divisor
from substrax.rng import require_key
from substrax.solver import (
    guard_unconverged_tangents,
    is_successful,
    nan_when_false,
    Status,
)

from calibrax.core._validation import validate_scalar_numeric
from calibrax.metrics._utils import (
    _EPSILON,
    _promote_working_float,
    safe_divide,
    safe_log,
    safe_root,
)
from calibrax.metrics.functional._unbalanced_sinkhorn import (
    unbalanced_sinkhorn_divergence,
    unbalanced_sinkhorn_plan,
)
from calibrax.metrics.kernels import GaussianKernel, Kernel


__all__ = [
    "MMD_REGISTRY_KERNEL",
    "SLICED_WASSERSTEIN_PROJECTIONS",
    "SLICED_WASSERSTEIN_REGISTRY_SEED",
    "SinkhornResult",
    "bregman_divergence",
    "chi_squared_divergence",
    "f_divergence",
    "hellinger_distance",
    "js_divergence",
    "kl_divergence",
    "kolmogorov_smirnov_distance",
    "mmd",
    "mmd_squared_unbiased",
    "registry_mmd",
    "registry_mmd_squared_unbiased",
    "registry_sliced_wasserstein",
    "renyi_divergence",
    "reverse_kl_divergence",
    "sinkhorn_divergence",
    "sinkhorn_plan",
    "sliced_wasserstein",
    "total_variation",
    "unbalanced_sinkhorn_divergence",
    "unbalanced_sinkhorn_plan",
    "wasserstein_1d",
]


# Renyi divergence is undefined at alpha = 1; treat values this close as 1.
_ALPHA_ONE_TOLERANCE = 1e-10


def kl_divergence(p: ArrayLike, q: ArrayLike) -> jax.Array:
    """Kullback-Leibler divergence: ``sum(p * log(p / q))``.

    Measures information lost when q is used to approximate p.
    NOT symmetric: ``KL(p||q) != KL(q||p)``.

    Note:
        Direction: LOWER (0.0 = identical distributions).
        Range: [0, inf).
        Not symmetric, not a true metric.
        Requires p and q to be probability vectors (sum to ~1).

    Args:
        p: True distribution (probability vector).
        q: Approximate distribution (probability vector).

    Returns:
        KL divergence as a scalar value.

    Examples:
        >>> import jax.numpy as jnp
        >>> p = jnp.array([0.5, 0.5])
        >>> kl_divergence(p, p)
        0.0
    """
    p_arr = jnp.asarray(p).ravel()
    q_arr = jnp.asarray(q).ravel()
    # Only sum where p > 0 (0 * log(0/q) = 0 by convention)
    ratio = safe_divide(p_arr, q_arr)
    terms = p_arr * safe_log(ratio)
    # Zero out terms where p is essentially zero
    terms = jnp.asarray(jnp.where(p_arr > _EPSILON, terms, 0.0))
    return jnp.sum(terms)


def reverse_kl_divergence(p: ArrayLike, q: ArrayLike) -> jax.Array:
    """Reverse KL divergence: ``KL(q || p)``.

    Mode-seeking variant, useful for variational inference.
    Penalizes q for placing mass where p has none.

    Note:
        Direction: LOWER (0.0 = identical distributions).
        Range: [0, inf).
        Not symmetric. ``reverse_kl(p,q) = kl(q,p)``.

    Args:
        p: First distribution.
        q: Second distribution.

    Returns:
        Reverse KL divergence as a scalar value.
    """
    return kl_divergence(q, p)


def js_divergence(p: ArrayLike, q: ArrayLike) -> jax.Array:
    """Jensen-Shannon divergence.

    Symmetric, bounded version of KL divergence:
    ``JS(p,q) = 0.5 * KL(p||m) + 0.5 * KL(q||m)`` where ``m = 0.5*(p+q)``.

    Note:
        Direction: LOWER (0.0 = identical distributions).
        Range: [0, ln(2)] with natural log.
        Symmetric. Square root of JS is a true metric.

    Args:
        p: First probability vector.
        q: Second probability vector.

    Returns:
        JS divergence as a scalar value.

    Examples:
        >>> import jax.numpy as jnp
        >>> p = jnp.array([0.5, 0.5])
        >>> js_divergence(p, p)
        0.0
    """
    p_arr = jnp.asarray(p).ravel()
    q_arr = jnp.asarray(q).ravel()
    m = 0.5 * (p_arr + q_arr)
    return 0.5 * kl_divergence(p_arr, m) + 0.5 * kl_divergence(q_arr, m)


def total_variation(p: ArrayLike, q: ArrayLike) -> jax.Array:
    """Total variation distance: ``0.5 * sum(|p - q|)``.

    Both an f-divergence and an integral probability metric.
    Bounded [0, 1] for probability vectors.

    Note:
        Direction: LOWER (0.0 = identical).
        Range: [0, 1].
        True metric. Symmetric.

    Args:
        p: First probability vector.
        q: Second probability vector.

    Returns:
        Total variation distance as a scalar value.
    """
    p_arr = jnp.asarray(p).ravel()
    q_arr = jnp.asarray(q).ravel()
    return 0.5 * jnp.sum(jnp.abs(p_arr - q_arr))


def hellinger_distance(p: ArrayLike, q: ArrayLike) -> jax.Array:
    """Hellinger distance between probability distributions.

    ``H(p,q) = sqrt(0.5 * sum((sqrt(p) - sqrt(q))^2))``.
    Related to TV by Pinsker's inequality.

    Note:
        Direction: LOWER (0.0 = identical).
        Range: [0, 1].
        True metric. Symmetric.

    Args:
        p: First probability vector.
        q: Second probability vector.

    Returns:
        Hellinger distance as a scalar value.
    """
    p_arr = jnp.asarray(p).ravel()
    q_arr = jnp.asarray(q).ravel()
    diff = safe_root(jnp.maximum(p_arr, 0.0)) - safe_root(jnp.maximum(q_arr, 0.0))
    return safe_root(0.5 * jnp.sum(diff**2))


def chi_squared_divergence(p: ArrayLike, q: ArrayLike) -> jax.Array:
    """Pearson chi-squared divergence: ``sum((p - q)^2 / q)``.

    NOT symmetric. Sensitive to q near zero.

    Note:
        Direction: LOWER (0.0 = identical).
        Range: [0, inf).
        Not symmetric. Uses safe_divide for numerical stability.

    Args:
        p: Observed distribution.
        q: Expected distribution.

    Returns:
        Chi-squared divergence as a scalar value.
    """
    p_arr = jnp.asarray(p).ravel()
    q_arr = jnp.asarray(q).ravel()
    return jnp.sum(safe_divide((p_arr - q_arr) ** 2, q_arr))


def renyi_divergence(p: ArrayLike, q: ArrayLike, *, alpha: float = 0.5) -> jax.Array:
    """Renyi alpha-divergence.

    ``D_alpha(p||q) = 1/(alpha-1) * log(sum(p^alpha * q^(1-alpha)))``.
    Generalizes KL (alpha -> 1).

    Note:
        Direction: LOWER (0.0 = identical).
        Range: [0, inf).
        Not symmetric.

    Args:
        p: First probability vector.
        q: Second probability vector.
        alpha: Order parameter. Must not equal 1.0 (use KL instead).

    Returns:
        Renyi divergence as a scalar value.

    Raises:
        ValueError: If alpha equals 1.0.
    """
    if abs(alpha - 1.0) < _ALPHA_ONE_TOLERANCE:
        msg = "alpha=1.0 is undefined for Renyi divergence; use kl_divergence instead"
        raise ValueError(msg)
    p_arr = jnp.asarray(p).ravel()
    q_arr = jnp.asarray(q).ravel()
    # Avoid 0^alpha issues
    p_safe = jnp.maximum(p_arr, _EPSILON)
    q_safe = jnp.maximum(q_arr, _EPSILON)
    integrand = jnp.sum(p_safe**alpha * q_safe ** (1.0 - alpha))
    return (1.0 / (alpha - 1.0)) * safe_log(integrand)


def f_divergence(
    p: ArrayLike,
    q: ArrayLike,
    *,
    generator: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    """Unified f-divergence with arbitrary convex generator.

    ``D_f(p||q) = sum(q * f(p / q))`` where f is convex with f(1) = 0.

    Note:
        Direction: LOWER (0.0 = identical if f(1)=0).
        Range: [0, inf).
        Recovers KL (f(u)=u*log(u)), TV (f(u)=0.5*|u-1|),
        Hellinger, chi-squared as special cases.

    Args:
        p: First probability vector.
        q: Second probability vector.
        generator: Convex function f with f(1) = 0.

    Returns:
        f-divergence as a scalar value.
    """
    p_arr = jnp.asarray(p).ravel()
    q_arr = jnp.asarray(q).ravel()
    ratio = safe_divide(p_arr, q_arr)
    return jnp.sum(q_arr * generator(ratio))


def wasserstein_1d(p: ArrayLike, q: ArrayLike) -> jax.Array:
    """1D Wasserstein-1 (Earth Mover's) distance between samples.

    For 1D data: sort both, take mean absolute difference.
    Operates on sample arrays, not probability vectors.

    Note:
        Direction: LOWER (0.0 = identical distributions).
        Range: [0, inf).
        True metric. Symmetric.

    Args:
        p: First sample array.
        q: Second sample array.

    Returns:
        Wasserstein-1 distance as a scalar value.
    """
    p_sorted = jnp.sort(jnp.asarray(p).ravel())
    q_sorted = jnp.sort(jnp.asarray(q).ravel())
    return jnp.mean(jnp.abs(p_sorted - q_sorted))


# The unbiased estimator averages over pairs of distinct samples.
_MIN_UNBIASED_SAMPLES = 2

# The registry calls metrics as ``fn(predictions, targets)``, so its MMD entries fix the kernel.
MMD_REGISTRY_KERNEL = GaussianKernel(bandwidth=1.0)


def _as_samples(values: jax.Array) -> jax.Array:
    """A sample matrix; a vector is one feature per sample."""
    return values[:, None] if values.ndim == 1 else values


def _normalised_weights(
    weights: ArrayLike | None, count: int, dtype: jnp.dtype, side: str
) -> jax.Array:
    """Sample weights scaled to sum 1; ``None`` weighs every sample equally.

    Args:
        weights: One weight per sample, or ``None``.
        count: The number of samples.
        dtype: The working floating dtype.
        side: ``"x"`` or ``"y"``, for the error message.

    Returns:
        The weights, shape ``(count,)``, summing to 1.

    Raises:
        ValueError: If ``weights`` is not a vector with one entry per sample.
    """
    values = jnp.ones((count,), dtype) if weights is None else jnp.asarray(weights).astype(dtype)
    if values.shape != (count,):
        msg = f"{side} weights must have shape ({count},), got {values.shape}"
        raise ValueError(msg)
    return values / jnp.sum(values)


def _quadratic_form(left: jax.Array, matrix: jax.Array, right: jax.Array) -> jax.Array:
    """``left^T matrix right``, its products at full working precision on every backend."""
    highest = jax.lax.Precision.HIGHEST
    return jnp.dot(left, jnp.dot(matrix, right, precision=highest), precision=highest)


def _off_diagonal(matrix: jax.Array) -> jax.Array:
    """``matrix`` with its diagonal set to 0."""
    return jnp.where(jnp.eye(matrix.shape[0], dtype=bool), 0.0, matrix)


def _mmd_terms(  # noqa: DOC502  # raised by _normalised_weights
    x: ArrayLike,
    y: ArrayLike,
    kernel: Kernel,
    a: ArrayLike | None,
    b: ArrayLike | None,
    *,
    unbiased: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The weighted kernel means ``A = a^T K_xx a``, ``B = b^T K_yy b`` and ``C = a^T K_xy b``.

    With ``unbiased``, ``A`` and ``B`` leave out the diagonal and divide by
    ``sum_{i != j} a_i a_j = 1 - sum a_i^2``: for weights fixed before sampling, each is then an
    unbiased estimate of its kernel's expectation over two independent draws.

    Args:
        x: First sample matrix; a vector is one feature per sample.
        y: Second sample matrix.
        kernel: The kernel.
        a: Weights of ``x``'s samples, or ``None`` for equal weights.
        b: Weights of ``y``'s samples, or ``None`` for equal weights.
        unbiased: Whether to leave out the within-sample diagonals.

    Returns:
        ``(A, B, C)``.

    Raises:
        ValueError: If ``unbiased`` and a side holds fewer than two samples, or a weight vector
            does not have one entry per sample.
    """
    x_arr, y_arr = _promote_working_float(jnp.asarray(x), jnp.asarray(y))
    x_arr, y_arr = _as_samples(x_arr), _as_samples(y_arr)
    n, m = x_arr.shape[0], y_arr.shape[0]
    if unbiased and (n < _MIN_UNBIASED_SAMPLES or m < _MIN_UNBIASED_SAMPLES):
        msg = f"the unbiased estimate needs two samples on each side, got {n} and {m}"
        raise ValueError(msg)
    a_arr = _normalised_weights(a, n, x_arr.dtype, "x")
    b_arr = _normalised_weights(b, m, x_arr.dtype, "y")
    kxx, kyy = kernel(x_arr, x_arr), kernel(y_arr, y_arr)
    between = _quadratic_form(a_arr, kernel(x_arr, y_arr), b_arr)
    if not unbiased:
        return _quadratic_form(a_arr, kxx, a_arr), _quadratic_form(b_arr, kyy, b_arr), between
    within_x = _quadratic_form(a_arr, _off_diagonal(kxx), a_arr) / (1.0 - jnp.dot(a_arr, a_arr))
    within_y = _quadratic_form(b_arr, _off_diagonal(kyy), b_arr) / (1.0 - jnp.dot(b_arr, b_arr))
    return within_x, within_y, between


def mmd(  # noqa: DOC502  # raised by _mmd_terms
    x: ArrayLike,
    y: ArrayLike,
    *,
    kernel: Kernel,
    a: ArrayLike | None = None,
    b: ArrayLike | None = None,
) -> jax.Array:
    """Maximum Mean Discrepancy: the kernel distance between the samples' mean embeddings.

    ``MMD_b = ||mu_x - mu_y||_H``, Gretton et al. (2012, JMLR 13, eq. 5): the biased
    V-statistic, the root of ``A + B - 2C`` with ``A = a^T K(x, x) a``, ``B = b^T K(y, y) b``
    and ``C = a^T K(x, y) b``. It is a norm, so it is non-negative by construction, zero
    exactly when the weighted empirical distributions have the same embedding, and for a
    characteristic kernel (Gaussian, Laplace) a metric between them. For the unbiased estimate
    of ``MMD^2`` a two-sample test uses, see ``mmd_squared_unbiased``.

    Weights make a fixed-shape subset a 0/1 mask, so one compiled program serves every subset:
    zero-weight samples drop out exactly.

    Note:
        Direction: LOWER (0.0 = identical distributions).
        Range: [0, inf).
        True metric for a characteristic kernel. Symmetric.

    Args:
        x: First sample matrix (n_samples, n_features); a vector is one feature per sample.
        y: Second sample matrix (m_samples, n_features).
        kernel: The kernel, for example ``GaussianKernel(bandwidth=...)`` from
            ``calibrax.metrics.kernels``.
        a: Non-negative weights of ``x``'s samples, shape ``(n_samples,)``, with a positive sum;
            scaled to sum 1. ``None`` weighs every sample equally.
        b: The same for ``y``.

    Returns:
        MMD as a scalar value, in the promoted floating dtype of ``x`` and ``y``.

    Raises:
        ValueError: If ``a`` or ``b`` does not have one entry per sample.
    """
    within_x, within_y, between = _mmd_terms(x, y, kernel, a, b, unbiased=False)
    # A norm's square: below 0 only by rounding.
    return safe_root(jnp.maximum(within_x + within_y - 2.0 * between, 0.0))


def mmd_squared_unbiased(  # noqa: DOC502  # raised by _mmd_terms
    x: ArrayLike,
    y: ArrayLike,
    *,
    kernel: Kernel,
    a: ArrayLike | None = None,
    b: ArrayLike | None = None,
) -> jax.Array:
    """The unbiased estimate of ``MMD^2``, the U-statistic ``MMD^2_u``.

    Gretton et al. (2012, JMLR 13, Lemma 6): the within-sample kernel means exclude the
    diagonal, so the expectation is ``MMD^2`` exactly. With weights, each within-sample mean is
    ``sum_{i != j} a_i a_j k(x_i, x_j) / sum_{i != j} a_i a_j``, unbiased for weights fixed
    before sampling; a 0/1 mask gives the U-statistic of the kept samples. Between samples of
    one distribution it is negative about half the time; that is information a two-sample test
    and KID (Binkowski et al. 2018) use, so it is not clamped. For a distance, see ``mmd``.

    Note:
        Direction: LOWER (0.0 in expectation for identical distributions).
        Range: (-inf, inf).
        Symmetric.

    Args:
        x: First sample matrix (n_samples, n_features), at least two samples.
        y: Second sample matrix (m_samples, n_features), at least two samples.
        kernel: The kernel, for example ``GaussianKernel(bandwidth=...)`` from
            ``calibrax.metrics.kernels``.
        a: Non-negative weights of ``x``'s samples, shape ``(n_samples,)``, with at least two
            positive entries; scaled to sum 1. ``None`` weighs every sample equally.
        b: The same for ``y``.

    Returns:
        The unbiased ``MMD^2`` estimate as a scalar value.

    Raises:
        ValueError: If a sample matrix holds fewer than two samples, or ``a`` or ``b`` does not
            have one entry per sample.
    """
    within_x, within_y, between = _mmd_terms(x, y, kernel, a, b, unbiased=True)
    return within_x + within_y - 2.0 * between


def registry_mmd(x: ArrayLike, y: ArrayLike) -> jax.Array:
    """``mmd`` with ``MMD_REGISTRY_KERNEL``, the registry's fixed kernel.

    Args:
        x: First sample matrix (n_samples, n_features).
        y: Second sample matrix (m_samples, n_features).

    Returns:
        MMD as a scalar value.
    """
    return mmd(x, y, kernel=MMD_REGISTRY_KERNEL)


def registry_mmd_squared_unbiased(x: ArrayLike, y: ArrayLike) -> jax.Array:
    """``mmd_squared_unbiased`` with ``MMD_REGISTRY_KERNEL``, the registry's fixed kernel.

    Args:
        x: First sample matrix (n_samples, n_features), at least two samples.
        y: Second sample matrix (m_samples, n_features), at least two samples.

    Returns:
        The unbiased ``MMD^2`` estimate as a scalar value.
    """
    return mmd_squared_unbiased(x, y, kernel=MMD_REGISTRY_KERNEL)


_COST_MATRIX_NDIM = 2
_BATCHED_COST_NDIM = 3
_DEFAULT_RELATIVE_REGULARIZATION = 0.05
_SINKHORN_CHECK_INTERVAL = 10
_SINKHORN_IN_PROGRESS = -1
_SINKHORN_ROW_CHUNK = 64
_SINKHORN_MIN_DEFAULT_THRESHOLD = 1e-6
_SINKHORN_AXIS_REDUCTION_PASSES = 2.0
_SINKHORN_PER_ENTRY_ROUNDING_OPS = 30.0


def _default_sinkhorn_threshold(n_rows: int, n_cols: int, dtype: jnp.dtype) -> float:
    """Derive default mass-relative L1 row-marginal tolerance from working precision and size.

    At an IEEE-754 dual fixed point on an ``(n_rows, n_cols)`` coupling in working precision
    with unit roundoff ``u = 0.5 * eps(dtype)``, one log-domain row/column dual step
    (``logsumexp`` over ``n_cols`` columns and ``n_rows`` rows) followed by primal coupling
    row-sum evaluation ``sum_j exp(z_ij)`` over ``n_cols`` columns and L1 defect accumulation
    across ``n_rows`` rows performs two reductions along each axis — incurring first-order
    summation rounding ``2 * (gamma_{n_rows} + gamma_{n_cols}) = 2 * (n_rows + n_cols) * u +
    O(u^2)`` (Higham 2002, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.,
    Section 3.1, Eq. 3.4 and Section 4.2, Eq. 4.4) — plus per-entry ``exp``/``log`` arithmetic
    budgeted by LAPACK's ``30 * u`` scalar stability factor. Flooring at ``1e-6`` preserves
    standard iterative stopping in ``float64`` (Peyre & Cuturi 2019, Eq. 4.23; Barrett et al.
    1994, Section 4.2) while placing ``float32`` defaults cleanly above the eager/compiled
    ``float32`` residual rounding floor across problem sizes.
    """
    unit_round = 0.5 * float(jnp.finfo(dtype).eps)
    op_budget = (
        _SINKHORN_AXIS_REDUCTION_PASSES * float(n_rows + n_cols) + _SINKHORN_PER_ENTRY_ROUNDING_OPS
    )
    return max(_SINKHORN_MIN_DEFAULT_THRESHOLD, op_budget * unit_round)


class SinkhornResult(NamedTuple):
    """Entropic optimal transport coupling and fixed-point convergence diagnostics.

    Attributes:
        plan: Non-negative transport coupling tensor matching ``cost.shape``
            (``(n, m)`` or ``(batch, n, m)``). Differentiating ``plan`` when
            ``~converged`` (unsuccessful :attr:`status`) propagates ``NaN``
            tangents via :func:`substrax.solver.guard_unconverged_tangents`
            rather than an invalid non-KKT direction.
        marginal_error: L1 row-marginal residual ``||P 1 - target_a||_1``
            of the returned coupling (scalar for 2D ``cost``, shape ``(batch,)``
            for 3D ``cost``).
        converged: Boolean success indicator ``is_successful(status)`` —
            ``True`` for :attr:`~substrax.solver.Status.SUCCESS`, ``False`` for
            :attr:`~substrax.solver.Status.STALLED`,
            :attr:`~substrax.solver.Status.MAX_ITERS`, and
            :attr:`~substrax.solver.Status.NONFINITE` (scalar for 2D ``cost``,
            shape ``(batch,)`` for 3D ``cost``).
        status: Traced ``int32`` :class:`substrax.solver.Status` code reporting
            :attr:`~substrax.solver.Status.SUCCESS` when
            ``marginal_error <= threshold * total_mass``,
            :attr:`~substrax.solver.Status.STALLED` when dual potentials reach
            an exact floating-point fixed point above ``threshold * total_mass``,
            :attr:`~substrax.solver.Status.MAX_ITERS` when ``max_iter`` is
            exhausted while iterates are still moving, or
            :attr:`~substrax.solver.Status.NONFINITE` when inputs or iterates
            become non-finite (scalar for 2D ``cost``, shape ``(batch,)`` for
            3D ``cost``).
    """

    plan: jax.Array
    marginal_error: jax.Array
    converged: jax.Array
    status: jax.Array


def _sinkhorn_target_row_marginal(
    mu: jax.Array,
    nu: jax.Array,
    active_a: jax.Array,
    active_b: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute effective target row marginal ``(|b|_1 / |a|_1) * a`` and validity flag.

    Because each Sinkhorn dual step ends on the column update ``g_next``, the converged
    plan satisfies ``P^T 1 = b`` and ``P 1 = (|b|_1 / |a|_1) a`` whenever both marginals
    carry positive mass (reducing to ``a`` when ``|a|_1 == |b|_1``).

    Args:
        mu: Non-negative row marginal of shape ``(n_rows,)``.
        nu: Non-negative column marginal of shape ``(n_cols,)``.
        active_a: Boolean mask ``mu > 0``.
        active_b: Boolean mask ``nu > 0``.

    Returns:
        Pair ``(target_a, valid)`` where ``target_a`` has shape ``(n_rows,)`` and
        ``valid`` is scalar boolean ``any(active_a) & any(active_b)``.
    """
    zero = jnp.zeros((), dtype=mu.dtype)
    one = jnp.ones((), dtype=mu.dtype)
    valid = jnp.any(active_a) & jnp.any(active_b)
    mass_a = jnp.sum(jnp.where(active_a, mu, zero))
    mass_b = jnp.sum(jnp.where(active_b, nu, zero))
    safe_mass_a = jnp.where(mass_a > zero, mass_a, one)
    target_a = jnp.where(active_a & valid, (mass_b / safe_mass_a) * mu, zero)
    return target_a, valid


def _sinkhorn_half_update(
    dual_in: jax.Array,
    shifted_cost: jax.Array,
    log_in: jax.Array,
    *,
    safe_eps: jax.Array,
    active_in: jax.Array,
    active_out: jax.Array,
    reduce_cols: bool,
) -> jax.Array:
    """Compute one masked log-domain Sinkhorn half-step along rows or columns."""
    dtype = shifted_cost.dtype
    zero = jnp.zeros((), dtype=dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    any_in = jnp.any(active_in)
    if reduce_cols:
        terms = jnp.where(
            active_in[None, :],
            log_in[None, :] + (dual_in[None, :] - shifted_cost) / safe_eps,
            neg_inf,
        )
        raw = -safe_eps * jax.nn.logsumexp(jnp.where(any_in, terms, zero), axis=1)
    else:
        terms = jnp.where(
            active_in[:, None],
            log_in[:, None] + (dual_in[:, None] - shifted_cost) / safe_eps,
            neg_inf,
        )
        raw = -safe_eps * jax.nn.logsumexp(jnp.where(any_in, terms, zero), axis=0)
    return jnp.where(active_out & any_in, raw, zero)


def _classify_sinkhorn_checkpoint(
    potentials: tuple[jax.Array, jax.Array],
    err_cand: jax.Array,
    *,
    tol_mass: jax.Array,
    exact_fixed_point: jax.Array,
    at_limit: jax.Array,
    params_valid: jax.Array,
) -> jax.Array:
    """Classify a Sinkhorn check step into ``Status`` or ``_SINKHORN_IN_PROGRESS``."""
    f_next, g_next = potentials
    finite_ok = (
        params_valid
        & jnp.all(jnp.isfinite(f_next))
        & jnp.all(jnp.isfinite(g_next))
        & jnp.isfinite(err_cand)
    )
    after_tol = jnp.where(
        exact_fixed_point,
        jnp.int32(int(Status.STALLED)),
        jnp.where(at_limit, jnp.int32(int(Status.MAX_ITERS)), jnp.int32(_SINKHORN_IN_PROGRESS)),
    )
    return jnp.where(
        ~finite_ok,
        jnp.int32(int(Status.NONFINITE)),
        jnp.where(err_cand <= tol_mass, jnp.int32(int(Status.SUCCESS)), after_tol),
    )


def _sinkhorn_plan_from_potentials(
    f_in: jax.Array,
    g_in: jax.Array,
    shifted_cost: jax.Array,
    log_mu: jax.Array,
    log_nu: jax.Array,
    *,
    safe_eps: jax.Array,
    active_row: jax.Array,
    active_col: jax.Array,
) -> jax.Array:
    """Materialize ``P_{ij} = a_i b_j exp((f_i + g_j - C_{ij}) / eps)`` on active support."""
    zero = jnp.zeros((), dtype=shifted_cost.dtype)
    active_2d = active_row[:, None] & active_col[None, :]
    exponent = jnp.where(
        active_2d,
        log_mu[:, None]
        + log_nu[None, :]
        + (f_in[:, None] + g_in[None, :] - shifted_cost) / safe_eps,
        zero,
    )
    return jnp.where(active_2d, jnp.exp(exponent), zero)


def _sinkhorn_chunked_row_marginal_error(
    potentials: tuple[jax.Array, jax.Array],
    shifted_cost: jax.Array,
    logs_and_target: tuple[jax.Array, jax.Array, jax.Array],
    *,
    safe_eps: jax.Array,
    active_axes: tuple[jax.Array, jax.Array],
    valid: jax.Array,
) -> jax.Array:
    """Compute exact L1 row-marginal error ``||P 1 - target_a||_1`` in bounded row chunks.

    Evaluating ``||P 1 - target_a||_1`` directly on materialized coupling rows (rather than
    ``target_a * exp((f - update_f(g)) / eps)``, which cancels identically to ``0`` at any
    rounded fixed point ``update_f(g) == f``) measures the true marginal defect of the
    returned coupling while carrying only 1D ``(active_row, active_col)`` masks and bounding
    temporary scratch memory to ``O(min(n_rows, 64) * n_cols)``.
    """
    f_in, g_in = potentials
    log_mu, log_nu, target_a = logs_and_target
    active_row, active_col = active_axes
    n_rows, n_cols = shifted_cost.shape
    zero = jnp.zeros((), dtype=shifted_cost.dtype)
    if n_rows <= _SINKHORN_ROW_CHUNK:
        plan_all = _sinkhorn_plan_from_potentials(
            f_in,
            g_in,
            shifted_cost,
            log_mu,
            log_nu,
            safe_eps=safe_eps,
            active_row=active_row,
            active_col=active_col,
        )
        return jnp.where(valid, jnp.sum(jnp.abs(jnp.sum(plan_all, axis=1) - target_a)), zero)

    full_chunks, rem = divmod(n_rows, _SINKHORN_ROW_CHUNK)

    def chunk_body(chunk_idx: int, acc: jax.Array) -> jax.Array:
        start = chunk_idx * _SINKHORN_ROW_CHUNK
        c_blk = jax.lax.dynamic_slice(shifted_cost, (start, 0), (_SINKHORN_ROW_CHUNK, n_cols))
        act_r_blk = jax.lax.dynamic_slice(active_row, (start,), (_SINKHORN_ROW_CHUNK,))
        f_blk = jax.lax.dynamic_slice(f_in, (start,), (_SINKHORN_ROW_CHUNK,))
        lmu_blk = jax.lax.dynamic_slice(log_mu, (start,), (_SINKHORN_ROW_CHUNK,))
        ta_blk = jax.lax.dynamic_slice(target_a, (start,), (_SINKHORN_ROW_CHUNK,))
        p_blk = _sinkhorn_plan_from_potentials(
            f_blk,
            g_in,
            c_blk,
            lmu_blk,
            log_nu,
            safe_eps=safe_eps,
            active_row=act_r_blk,
            active_col=active_col,
        )
        return acc + jnp.sum(jnp.abs(jnp.sum(p_blk, axis=1) - ta_blk))

    total = jax.lax.fori_loop(0, full_chunks, chunk_body, zero)
    if rem > 0:
        tail = full_chunks * _SINKHORN_ROW_CHUNK
        p_rem = _sinkhorn_plan_from_potentials(
            f_in[tail:],
            g_in,
            shifted_cost[tail:],
            log_mu[tail:],
            log_nu,
            safe_eps=safe_eps,
            active_row=active_row[tail:],
            active_col=active_col,
        )
        total = total + jnp.sum(jnp.abs(jnp.sum(p_rem, axis=1) - target_a[tail:]))
    return jnp.where(valid, total, zero)


def _prepare_sinkhorn_cost_and_logs(
    cost: jax.Array,
    target_a: jax.Array,
    safe_nu: jax.Array,
    *,
    active_row: jax.Array,
    active_col: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Shift active cost by row and column active minima and compute masked log-marginals."""
    dtype = cost.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    pos_inf = jnp.asarray(jnp.inf, dtype=dtype)
    active_2d = active_row[:, None] & active_col[None, :]
    clean_cost = jnp.where(active_2d, cost, zero)
    raw_row_min = jnp.min(jnp.where(active_2d, clean_cost, pos_inf), axis=1, keepdims=True)
    row_min = jnp.where(jnp.isfinite(raw_row_min), raw_row_min, zero)
    after_row = jnp.where(active_2d, clean_cost - row_min, zero)
    raw_col_min = jnp.min(jnp.where(active_2d, after_row, pos_inf), axis=0, keepdims=True)
    col_min = jnp.where(jnp.isfinite(raw_col_min), raw_col_min, zero)
    shifted_cost = jnp.where(active_2d, after_row - col_min, zero)
    log_mu = jnp.where(active_row, jnp.log(jnp.where(active_row, target_a, one)), zero)
    log_nu = jnp.where(active_col, jnp.log(jnp.where(active_col, safe_nu, one)), zero)
    return row_min, col_min, shifted_cost, log_mu, log_nu


def _sinkhorn_solve_potentials(
    cost: jax.Array,
    mu: jax.Array,
    nu: jax.Array,
    *,
    epsilon: jax.Array,
    max_iter: int,
    threshold: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Solve entropic OT dual potentials and coupling to mass-relative ``threshold``.

    Shared primal solver for both :func:`_entropic_ot` (which evaluates the scalar dual
    objective at the stop-gradient potentials and differentiates via the envelope theorem)
    and :func:`sinkhorn_plan` (which returns the coupling matrix and differentiates via
    implicit Schur-complement fixed-point equations). Rescales ``mu`` to ``target_a`` with
    total mass matching ``nu`` so dual potentials do not drift when ``sum(mu) != sum(nu)``,
    preconditions active support by subtracting active row minima and active column minima
    using ``jnp.where`` masking (so zero-mass rows or columns carrying ``+inf`` cost never
    form ``0 * inf`` and large row or column offsets cancel before iteration), evaluates the
    bounded-chunk coupling L1 row-marginal violation ``||P 1 - target_a||_1`` every 10th
    update without materializing an ``(n_rows, n_cols)`` coupling or boolean mask buffer
    inside the loop, tests mass-relative stopping ``err <= threshold * sum(target_a)``
    (Barrett et al. 1994; Peyre & Cuturi 2019) while classifying exact floating-point
    fixed-point stationarity ``(f_next == f_curr) & (g_next == g_curr)`` above tolerance as
    unsuccessful :attr:`~substrax.solver.Status.STALLED`, and restores row and column offsets
    onto ``(f, g)`` before returning.

    Args:
        cost: Pairwise cost matrix of shape ``(n_rows, n_cols)``.
        mu: Non-negative row marginal of shape ``(n_rows,)``.
        nu: Non-negative column marginal of shape ``(n_cols,)``.
        epsilon: Positive scalar entropic regularization strength.
        max_iter: Maximum number of dual updates.
        threshold: Non-negative mass-relative L1 row-marginal convergence tolerance.

    Returns:
        Quintuple ``(f, g, plan, marginal_error, status)`` of unshifted row potential
        ``(n_rows,)``, unshifted column potential ``(n_cols,)``, coupling matrix
        ``(n_rows, n_cols)``, scalar L1 row-marginal residual, and ``int32``
        :class:`substrax.solver.Status` code.
    """
    dtype = cost.dtype
    zero, one = jnp.zeros((), dtype=dtype), jnp.ones((), dtype=dtype)

    params_valid = (
        jnp.all(jnp.isfinite(mu))
        & jnp.all(jnp.isfinite(nu))
        & jnp.all(mu >= zero)
        & jnp.all(nu >= zero)
        & jnp.isfinite(epsilon)
        & (epsilon > zero)
    )
    safe_eps = jnp.where(params_valid, epsilon, one)
    safe_mu, safe_nu = jnp.where(params_valid, mu, zero), jnp.where(params_valid, nu, zero)
    target_a, has_mass = _sinkhorn_target_row_marginal(
        safe_mu, safe_nu, safe_mu > zero, safe_nu > zero
    )
    valid = has_mass & params_valid
    active_row, active_col = (safe_mu > zero) & valid, (safe_nu > zero) & valid
    tol_mass = jnp.asarray(threshold, dtype=dtype) * jnp.sum(target_a)
    row_min, col_min, shifted_cost, log_mu, log_nu = _prepare_sinkhorn_cost_and_logs(
        cost, target_a, safe_nu, active_row=active_row, active_col=active_col
    )

    def update_f(g_in: jax.Array) -> jax.Array:
        return _sinkhorn_half_update(
            g_in,
            shifted_cost,
            log_nu,
            safe_eps=safe_eps,
            active_in=active_col,
            active_out=active_row,
            reduce_cols=True,
        )

    def update_g(f_in: jax.Array) -> jax.Array:
        return _sinkhorn_half_update(
            f_in,
            shifted_cost,
            log_mu,
            safe_eps=safe_eps,
            active_in=active_row,
            active_out=active_col,
            reduce_cols=False,
        )

    def row_error(f_in: jax.Array, g_in: jax.Array) -> jax.Array:
        return _sinkhorn_chunked_row_marginal_error(
            (f_in, g_in),
            shifted_cost,
            (log_mu, log_nu, target_a),
            safe_eps=safe_eps,
            active_axes=(active_row, active_col),
            valid=valid,
        )

    def body(
        state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        f_curr, g_curr, step_count, err_curr, status_curr = state
        f_next = update_f(g_curr)
        g_next = update_g(f_next)
        next_step = step_count + jnp.int32(1)
        exact_fixed_point = jnp.all(f_next == f_curr) & jnp.all(g_next == g_curr)
        should_check = (
            ((next_step % _SINKHORN_CHECK_INTERVAL) == 0)
            | exact_fixed_point
            | (next_step >= max_iter)
        )

        def eval_check(_: None) -> tuple[jax.Array, jax.Array]:
            err_cand = row_error(f_next, g_next)
            next_status = _classify_sinkhorn_checkpoint(
                (f_next, g_next),
                err_cand,
                tol_mass=tol_mass,
                exact_fixed_point=exact_fixed_point,
                at_limit=next_step >= max_iter,
                params_valid=params_valid,
            )
            return err_cand, next_status

        err_next, status_next = jax.lax.cond(
            should_check,
            eval_check,
            lambda _: (err_curr, status_curr),
            operand=None,
        )
        return f_next, g_next, next_step, err_next, status_next

    f_init = update_f(jnp.zeros((cost.shape[1],), dtype=dtype))
    g_init = update_g(f_init)
    err_init = row_error(f_init, g_init)
    init_status = _classify_sinkhorn_checkpoint(
        (f_init, g_init),
        err_init,
        tol_mass=tol_mass,
        exact_fixed_point=jnp.asarray(False),
        at_limit=jnp.asarray(max_iter <= 1),
        params_valid=params_valid,
    )
    f_final, g_final, _, err_final, status_final = jax.lax.while_loop(
        lambda state: state[4] == jnp.int32(_SINKHORN_IN_PROGRESS),
        body,
        (f_init, g_init, jnp.int32(1), err_init, init_status),
    )

    plan_raw = _sinkhorn_plan_from_potentials(
        f_final,
        g_final,
        shifted_cost,
        log_mu,
        log_nu,
        safe_eps=safe_eps,
        active_row=active_row,
        active_col=active_col,
    )
    f_unshifted = jnp.where(active_row, f_final + row_min[:, 0], zero)
    g_unshifted = jnp.where(active_col, g_final + col_min[0, :], zero)
    return (
        nan_when_false(params_valid, f_unshifted),
        nan_when_false(params_valid, g_unshifted),
        nan_when_false(params_valid, plan_raw),
        nan_when_false(params_valid, err_final),
        status_final,
    )


def _entropic_ot(
    a: jax.Array, b: jax.Array, *, epsilon: jax.Array, max_iter: int, threshold: float
) -> jax.Array:
    """Entropic optimal transport ``OT_eps`` between uniform point clouds, squared Euclidean cost.

    Delegates primal solving to :func:`_sinkhorn_solve_potentials` until the row marginal's
    L1 error falls to ``threshold`` or ``max_iter`` updates have run, then evaluates the
    dual objective at the stop-gradient potentials: its gradient with respect to the cost
    is the transport plan by Danskin's envelope theorem, so ``jax.grad`` needs no pass
    through the iterations (Feydy et al. 2019, the GeomLoss construction).

    Args:
        a: Source point cloud of shape ``(n_a, d)``.
        b: Target point cloud of shape ``(n_b, d)``.
        epsilon: Positive scalar entropic regularization strength.
        max_iter: Maximum number of Sinkhorn dual iterations.
        threshold: L1 row-marginal convergence tolerance.

    Returns:
        Scalar entropic optimal transport objective value.
    """
    cost = jnp.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)
    mu = jnp.full((a.shape[0],), 1.0 / a.shape[0], dtype=cost.dtype)
    nu = jnp.full((b.shape[0],), 1.0 / b.shape[0], dtype=cost.dtype)
    log_mu = jnp.full(a.shape[0], -jnp.log(a.shape[0]), dtype=cost.dtype)
    log_nu = jnp.full(b.shape[0], -jnp.log(b.shape[0]), dtype=cost.dtype)
    f, g, _, _, _ = _sinkhorn_solve_potentials(
        jax.lax.stop_gradient(cost),
        mu,
        nu,
        epsilon=jax.lax.stop_gradient(epsilon),
        max_iter=max_iter,
        threshold=threshold,
    )
    f, g = jax.lax.stop_gradient(f), jax.lax.stop_gradient(g)
    log_plan = log_mu[:, None] + log_nu[None, :] + (f[:, None] + g[None, :] - cost) / epsilon
    return jnp.dot(f, mu) + jnp.dot(g, nu) - epsilon * (jnp.sum(jnp.exp(log_plan)) - 1.0)


def _sinkhorn_schur_solve(
    plan: jax.Array,
    active_b: jax.Array,
    valid: jax.Array,
    inv_r: jax.Array,
    schur_rhs: jax.Array,
) -> jax.Array:
    """Solve the symmetric Schur-complement linear system for dual tangent ``dv``.

    Uses :func:`jax.lax.custom_linear_solve` with ``symmetric=True``, Jacobi-preconditioned
    conjugate gradients (Cuturi et al. 2022, Section 3.2; Luise et al. 2018) with zero ridge,
    exact radix-2 right-hand-side rescaling via :func:`substrax.math.pow2_divisor` (preventing
    ``tol^2 * ||rhs||_2^2`` and inner products from underflowing to ``0 / 0 = NaN`` on tiny
    batched ``jacfwd`` / ``vmap`` tangent directions), relative tolerance equal to ``dtype``
    unit roundoff ``u``, and a ``10 * m`` Krylov iteration budget so forward-, reverse-, and
    second-order differentiation remain invariant to loss and tangent scale without storing
    Sinkhorn iterates.

    Args:
        plan: Coupling matrix ``P`` of shape ``(n_rows, n_cols)``.
        active_b: Boolean mask ``nu > 0`` of shape ``(n_cols,)``.
        valid: Scalar boolean indicating valid parameters and positive mass.
        inv_r: Safe reciprocal of row sums ``P 1`` of shape ``(n_rows,)``.
        schur_rhs: Right-hand side vector of shape ``(n_cols,)``.

    Returns:
        Column potential tangent ``dv`` of shape ``(n_cols,)``.
    """
    dtype = plan.dtype
    n_cols = plan.shape[1]
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    col_sums = jnp.sum(plan, axis=0)
    active_col = active_b & valid
    gauge = active_col.astype(dtype)
    gauge_norm = jnp.maximum(jnp.sum(gauge), one)
    u_round = 0.5 * float(jnp.finfo(dtype).eps)
    cg_tol = u_round
    cg_maxiter = 10 * n_cols
    schur_diag_act = col_sums - jnp.einsum("ij,i,ij->j", plan, inv_r, plan) + gauge / gauge_norm
    safe_diag = jnp.where(
        active_col,
        jnp.maximum(schur_diag_act, jnp.asarray(u_round, dtype=dtype)),
        one,
    )

    def matvec(vec: jax.Array) -> jax.Array:
        v_act = jnp.where(active_col, vec, zero)
        schur_v = col_sums * v_act - plan.T @ (inv_r * (plan @ v_act))
        gauge_v = gauge * (jnp.sum(gauge * v_act) / gauge_norm)
        inactive_v = jnp.where(active_col, zero, vec)
        return jnp.where(active_col, schur_v + gauge_v, zero) + inactive_v

    def solve_cg(mv: Callable[[jax.Array], jax.Array], rhs: jax.Array) -> jax.Array:
        rhs_clean = jnp.where(active_col, rhs, zero)
        rhs_max = jnp.max(jnp.abs(rhs_clean))
        has_rhs = rhs_max > zero
        scale = pow2_divisor(jnp.where(has_rhs, rhs_max, one))
        unit_rhs = jnp.where(has_rhs, rhs_clean / scale, jnp.ones_like(rhs_clean))
        unit_sol = _cg(
            mv,
            unit_rhs,
            tol=cg_tol,
            atol=0.0,
            maxiter=cg_maxiter,
            M=lambda r: r / safe_diag,
        )[0]
        return jnp.where(has_rhs & active_col, unit_sol * scale, zero)

    solved = jax.lax.custom_linear_solve(
        matvec,
        schur_rhs,
        solve=solve_cg,
        symmetric=True,
    )
    return jnp.where(active_col, solved, zero)


@functools.partial(jax.custom_jvp, nondiff_argnums=(4, 5))
def _sinkhorn_plan_implicit_core(
    cost: jax.Array,
    mu: jax.Array,
    nu: jax.Array,
    epsilon: jax.Array,
    max_iter: int,
    threshold: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Custom-JVP primitive for 2D Sinkhorn coupling, L1 row-marginal error, and solver status."""
    _, _, plan, err, status = _sinkhorn_solve_potentials(
        jax.lax.stop_gradient(cost),
        jax.lax.stop_gradient(mu),
        jax.lax.stop_gradient(nu),
        epsilon=jax.lax.stop_gradient(epsilon),
        max_iter=max_iter,
        threshold=threshold,
    )
    return plan, err, status


def _sinkhorn_plan_implicit(
    cost: jax.Array,
    mu: jax.Array,
    nu: jax.Array,
    epsilon: jax.Array,
    max_iter: int,
    threshold: float,
) -> SinkhornResult:
    """Typed wrapper around :func:`_sinkhorn_plan_implicit_core` with unconverged AD guard.

    Args:
        cost: Pairwise cost matrix of shape ``(n_rows, n_cols)``.
        mu: Non-negative row marginal of shape ``(n_rows,)``.
        nu: Non-negative column marginal of shape ``(n_cols,)``.
        epsilon: Positive scalar entropic regularization temperature.
        max_iter: Maximum number of dual updates.
        threshold: Non-negative mass-relative L1 row-marginal convergence tolerance.

    Returns:
        :class:`SinkhornResult` ``(plan, marginal_error, converged, status)`` where
        tangents of ``plan`` evaluate to ``NaN`` via
        :func:`substrax.solver.guard_unconverged_tangents` when ``~is_successful(status)``.
    """
    plan, err, status = cast(
        tuple[jax.Array, jax.Array, jax.Array],
        _sinkhorn_plan_implicit_core(cost, mu, nu, epsilon, max_iter, threshold),
    )
    err_sg = jax.lax.stop_gradient(err)
    status_sg = jax.lax.stop_gradient(status)
    ok = is_successful(status_sg)
    return SinkhornResult(
        plan=guard_unconverged_tangents(plan, ok),
        marginal_error=err_sg,
        converged=ok,
        status=status_sg,
    )


def _materialize_tangent(
    tangent: jax.Array | jax.custom_derivatives.SymbolicZero,
    primal: jax.Array,
) -> jax.Array:
    """Convert a ``SymbolicZero`` tangent into a zero array matching ``primal``."""
    if isinstance(tangent, jax.custom_derivatives.SymbolicZero):
        return jnp.zeros_like(primal)
    return tangent


def _sinkhorn_plan_implicit_jvp(
    max_iter: int,
    threshold: float,
    primals: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    tangents: tuple[
        jax.Array | jax.custom_derivatives.SymbolicZero,
        jax.Array | jax.custom_derivatives.SymbolicZero,
        jax.Array | jax.custom_derivatives.SymbolicZero,
        jax.Array | jax.custom_derivatives.SymbolicZero,
    ],
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array],
    tuple[
        jax.Array,
        jax.custom_derivatives.SymbolicZero,
        jax.custom_derivatives.SymbolicZero,
    ],
]:
    """Implicit JVP of the converged Sinkhorn coupling via Schur-complement KKT solve.

    Registered with ``symbolic_zeros=True`` so differentiating with respect to ``cost``,
    ``a``, or ``b`` alone skips materializing the ``(n_rows, n_cols)`` ``log(plan)``
    buffer needed only when ``regularization`` carries an active tangent, keeping
    reverse-mode temporary memory at a single ``(n_rows, n_cols)`` coupling matrix.

    Args:
        max_iter: Maximum number of dual updates.
        threshold: Non-negative mass-relative L1 row-marginal convergence tolerance.
        primals: Tuple ``(cost, mu, nu, epsilon)``.
        tangents: Tuple ``(d_cost, d_mu, d_nu, d_epsilon)`` (each array or ``SymbolicZero``).

    Returns:
        Pair ``((plan, err, status), (d_plan, SymbolicZero(err), SymbolicZero(status)))``.
    """
    cost, mu, nu, epsilon = primals
    raw_dc, raw_dmu, raw_dnu, raw_deps = tangents
    plan, err, status = cast(
        tuple[jax.Array, jax.Array, jax.Array],
        _sinkhorn_plan_implicit_core(cost, mu, nu, epsilon, max_iter, threshold),
    )
    zero = jnp.zeros((), dtype=plan.dtype)
    one = jnp.ones((), dtype=plan.dtype)
    params_valid = (
        jnp.all(jnp.isfinite(mu))
        & jnp.all(jnp.isfinite(nu))
        & jnp.all(mu >= zero)
        & jnp.all(nu >= zero)
        & jnp.isfinite(epsilon)
        & (epsilon > zero)
    )
    safe_eps = jnp.where(params_valid, epsilon, one)
    safe_mu = jnp.where(params_valid, mu, zero)
    safe_nu = jnp.where(params_valid, nu, zero)
    active_a = safe_mu > zero
    active_b = safe_nu > zero
    target_a, has_mass = _sinkhorn_target_row_marginal(safe_mu, safe_nu, active_a, active_b)
    valid = has_mass & params_valid
    active_row = active_a & valid
    active_col = active_b & valid
    active_2d = active_row[:, None] & active_col[None, :]
    inv_eps = jnp.where(valid, one / safe_eps, zero)
    safe_plan = jnp.where(active_2d, plan, zero)

    d_mu = _materialize_tangent(raw_dmu, mu)
    d_nu = _materialize_tangent(raw_dnu, nu)
    mass_a = jnp.sum(jnp.where(active_a, safe_mu, zero))
    mass_b = jnp.sum(jnp.where(active_b, safe_nu, zero))
    safe_mass_a = jnp.where(mass_a > zero, mass_a, one)
    d_mass_a = jnp.sum(jnp.where(active_a, d_mu, zero))
    d_mass_b = jnp.sum(jnp.where(active_b, d_nu, zero))
    da_eff = jnp.where(
        active_row,
        (mass_b / safe_mass_a) * (d_mu - (d_mass_a / safe_mass_a) * safe_mu)
        + (d_mass_b / safe_mass_a) * safe_mu,
        zero,
    )
    db_eff = jnp.where(active_col, d_nu, zero)

    d_cost_eff = jnp.where(active_2d, _materialize_tangent(raw_dc, cost), zero)
    if not isinstance(raw_deps, jax.custom_derivatives.SymbolicZero):
        log_ta = jnp.where(active_row, jnp.log(jnp.where(active_row, target_a, one)), zero)
        log_b = jnp.where(active_col, jnp.log(jnp.where(active_col, safe_nu, one)), zero)
        pos_p = (safe_plan > zero) & active_2d
        log_ratio = jnp.where(
            pos_p,
            jnp.log(jnp.where(pos_p, safe_plan, one)) - log_ta[:, None] - log_b[None, :],
            zero,
        )
        d_cost_eff = d_cost_eff + log_ratio * raw_deps

    row_sums = jnp.sum(safe_plan, axis=1)
    row_pos = (row_sums > zero) & active_row
    inv_r = jnp.where(row_pos, one / jnp.where(row_pos, row_sums, one), zero)
    plan_dc = (safe_plan * d_cost_eff) * inv_eps
    rhs_a = da_eff + jnp.sum(plan_dc, axis=1)
    rhs_b = db_eff + jnp.sum(plan_dc, axis=0)
    schur_rhs = jnp.where(active_col, rhs_b - safe_plan.T @ (inv_r * rhs_a), zero)

    dv = _sinkhorn_schur_solve(safe_plan, active_b, valid, inv_r, schur_rhs)
    du = jnp.where(active_row, inv_r * (rhs_a - safe_plan @ dv), zero)
    d_plan_valid = jnp.where(
        active_2d, safe_plan * (du[:, None] + dv[None, :] - d_cost_eff * inv_eps), zero
    )
    d_fallback = (
        _materialize_tangent(raw_dc, cost)
        + d_mu[:, None]
        + d_nu[None, :]
        + _materialize_tangent(raw_deps, epsilon)
    )
    d_plan = jnp.where(params_valid, d_plan_valid, d_fallback)
    err_zero = jax.custom_derivatives.SymbolicZero(jax.typeof(err).to_tangent_aval())
    status_zero = jax.custom_derivatives.SymbolicZero(jax.typeof(status).to_tangent_aval())
    return (plan, err, status), (d_plan, err_zero, status_zero)


_sinkhorn_plan_implicit_core.defjvp(_sinkhorn_plan_implicit_jvp, symbolic_zeros=True)


def _resolve_sinkhorn_epsilon(
    cost: jax.Array,
    mu: jax.Array,
    nu: jax.Array,
    base_eps: jax.Array,
    *,
    relative: bool,
) -> jax.Array:
    """Resolve absolute entropic temperature, scaling by ``stop_gradient(std(cost))`` when relative."""
    if not relative:
        return base_eps
    dtype = cost.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    c_sg = jax.lax.stop_gradient(cost)
    active_2d = (jax.lax.stop_gradient(mu) > zero)[:, None] & (jax.lax.stop_gradient(nu) > zero)[
        None, :
    ]
    # Include all finite entries of cost (matching population std(cost) over all entries while
    # skipping only non-finite zero-mass padded cells so +inf padding cannot poison epsilon).
    include = jnp.isfinite(c_sg) | active_2d
    count = jnp.maximum(jnp.sum(include.astype(dtype)), one)
    mean_c = jnp.sum(jnp.where(include, c_sg, zero)) / count
    var_c = jnp.sum(jnp.where(include, (c_sg - mean_c) ** 2, zero)) / count
    std_c = safe_root(var_c, order=2.0)
    cost_scale = jax.lax.stop_gradient(jnp.where(std_c > zero, std_c, one))
    return base_eps * cost_scale


def _sinkhorn_plan_single(
    cost: jax.Array,
    a: jax.Array | None,
    b: jax.Array | None,
    *,
    base_eps: jax.Array,
    relative_regularization: bool,
    max_iter: int,
    threshold: float,
) -> SinkhornResult:
    """Solve one 2D Sinkhorn coupling and return :class:`SinkhornResult`."""
    n_rows, n_cols = cost.shape
    dtype = cost.dtype
    mu = jnp.full((n_rows,), 1.0 / n_rows, dtype=dtype) if a is None else a
    nu = jnp.full((n_cols,), 1.0 / n_cols, dtype=dtype) if b is None else b
    eps = _resolve_sinkhorn_epsilon(cost, mu, nu, base_eps, relative=relative_regularization)
    return _sinkhorn_plan_implicit(cost, mu, nu, eps, max_iter, threshold)


def _validate_sinkhorn_marginal(
    marginal: jax.Array,
    *,
    name: str,
    expected_shapes: set[tuple[int, ...]],
    dtype: jnp.dtype,
) -> jax.Array:
    """Cast and validate an already-converted Sinkhorn marginal array.

    Args:
        marginal: Converted marginal array.
        name: Parameter name (``"a"`` or ``"b"``) for error messages.
        expected_shapes: Allowed shapes for ``marginal``.
        dtype: Target floating-point dtype.

    Returns:
        Marginal JAX array with ``dtype``.

    Raises:
        ValueError: If ``marginal.shape`` is not in ``expected_shapes`` or, when
            concrete, ``marginal`` contains non-finite or negative entries.
    """
    arr = marginal if marginal.dtype == dtype else marginal.astype(dtype)
    if arr.shape not in expected_shapes:
        msg = f"marginal {name} must have shape in {sorted(expected_shapes)}, got {arr.shape}"
        raise ValueError(msg)
    try:
        is_finite = bool(jnp.all(jnp.isfinite(arr)))
        has_negative = bool(jnp.any(arr < 0))
    except jax.errors.ConcretizationTypeError:
        return arr
    if not is_finite:
        msg = f"marginal {name} must be finite"
        raise ValueError(msg)
    if has_negative:
        msg = f"marginal {name} must be non-negative"
        raise ValueError(msg)
    return arr


def _validate_sinkhorn_hyperparameters(
    regularization: ArrayLike | None,
    max_iter: int,
    threshold: float | None,
) -> tuple[jax.Array | None, int, float | None]:
    """Validate Sinkhorn scalar hyperparameters, permitting traced 0-D ``regularization``."""
    eager_max_iter, _ = validate_scalar_numeric(max_iter, name="max_iter", allow_traced=False)
    if eager_max_iter is None or not math.isfinite(eager_max_iter) or eager_max_iter <= 0.0:
        msg = f"max_iter must be positive, got {max_iter}"
        raise ValueError(msg)
    resolved_thresh: float | None = None
    if threshold is not None:
        eager_thresh, _ = validate_scalar_numeric(threshold, name="threshold", allow_traced=False)
        if eager_thresh is None or not math.isfinite(eager_thresh) or eager_thresh < 0.0:
            msg = f"threshold must be non-negative, got {threshold}"
            raise ValueError(msg)
        resolved_thresh = float(eager_thresh)
    raw_reg: jax.Array | None = None
    if regularization is not None:
        eager_reg, raw_reg = validate_scalar_numeric(
            regularization, name="regularization", allow_traced=True
        )
        if eager_reg is not None and (not math.isfinite(eager_reg) or eager_reg <= 0.0):
            msg = f"regularization must be finite and positive, got {regularization}"
            raise ValueError(msg)
    return raw_reg, int(eager_max_iter), resolved_thresh


def _cast_sinkhorn_tensors(
    cost: ArrayLike,
    a: ArrayLike | None,
    b: ArrayLike | None,
    raw_reg: jax.Array | None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array, jnp.dtype]:
    """Convert raw Sinkhorn inputs once and resolve their common floating-point dtype."""
    raw_cost = jnp.asarray(cost)
    raw_a = None if a is None else jnp.asarray(a)
    raw_b = None if b is None else jnp.asarray(b)
    dtype_inputs: list[jax.Array] = [raw_cost]
    if raw_a is not None:
        dtype_inputs.append(raw_a)
    if raw_b is not None:
        dtype_inputs.append(raw_b)
    if raw_reg is not None and jnp.issubdtype(raw_reg.dtype, jnp.floating):
        dtype_inputs.append(raw_reg)
    dtype = jnp.result_type(*dtype_inputs, 0.0)
    cost_arr = raw_cost if raw_cost.dtype == dtype else raw_cost.astype(dtype)
    base_eps = (
        jnp.asarray(_DEFAULT_RELATIVE_REGULARIZATION, dtype=dtype)
        if raw_reg is None
        else raw_reg.astype(dtype)
    )
    return cost_arr, raw_a, raw_b, base_eps, dtype


def sinkhorn_plan(  # noqa: DOC503  # TypeError raised via _validate_sinkhorn_hyperparameters
    cost: ArrayLike,
    a: ArrayLike | None = None,
    b: ArrayLike | None = None,
    *,
    regularization: ArrayLike | None = 0.1,
    relative_regularization: bool = False,
    max_iter: int = 10_000,
    threshold: float | None = None,
) -> SinkhornResult:
    """Entropic optimal transport coupling matrix in log domain (Cuturi 2013).

    Solves the entropy-regularized Monge-Kantorovich coupling problem

        ``min_{P >= 0} <P, C> + eps * sum_{i,j} P_{ij} (log(P_{ij} / (a_i b_j)) - 1)``
        subject to ``P 1 = a`` and ``P^T 1 = b``

    via log-domain Sinkhorn-Knopp dual updates (Peyre & Cuturi 2019) preconditioned by
    active row and column minima and iterated until the bounded-chunk coupling L1 row-marginal
    residual (checked at step 1, every 10th step, exact fixed-point stationarity, and
    ``max_iter``) satisfies the mass-relative backward-error test
    ``marginal_error <= threshold * sum(b)`` (Barrett et al. 1994). Always returns
    :class:`SinkhornResult` ``(plan, marginal_error, converged, status)`` where
    ``status`` is a traced ``int32`` :class:`substrax.solver.Status` code
    (``SUCCESS``, ``STALLED``, ``MAX_ITERS``, or ``NONFINITE``) and ``converged`` is
    ``is_successful(status)``. When ``sum(a) != sum(b)`` (both positive), ``a`` is
    rescaled to ``(sum(b) / sum(a)) * a`` so the coupling satisfies ``P^T 1 = b`` and
    ``P 1 = (sum(b) / sum(a)) * a`` without dual drift.

    Differentiation with respect to ``cost``, ``a``, ``b``, and ``regularization``
    solves the symmetric Schur-complement fixed-point KKT system implicitly at the
    converged coupling via :func:`jax.lax.custom_linear_solve` (``symmetric=True``)
    with Jacobi-preconditioned conjugate gradients, zero ridge, exact radix-2
    right-hand-side rescaling (:func:`substrax.math.pow2_divisor`), unit-roundoff
    relative stopping tolerance ``u``, and a ``10 * m`` iteration budget (Luise et al.
    2018; Cuturi et al. 2022), keeping reverse-mode memory ``O(n * m)`` independent of
    ``max_iter`` and supporting ``jax.jit``, ``jax.vmap``, ``jax.grad``, ``jax.jacfwd``,
    and ``jax.hessian``. Tangents are returned for ``Status.SUCCESS`` and refused as
    ``NaN`` via :func:`substrax.solver.guard_unconverged_tangents` for unsuccessful
    statuses (``STALLED``, ``MAX_ITERS``, and ``NONFINITE``).

    Working-precision rounding floor and batch masking:
    - When ``threshold=None`` (the default), the mass-relative tolerance is derived from
      working precision ``u = 0.5 * eps(dtype)`` and problem dimensions ``(n, m)`` as
      ``max(1e-6, (2 * (n + m) + 30) * u)`` (Higham 2002, Section 3.1, Eq. 3.4 and
      Section 4.2, Eq. 4.4; Barrett et al. 1994, Section 4.2), evaluating to ``1e-6`` in
      ``float64`` and sitting above the ``float32`` dual/primal reduction rounding band
      (e.g. ``4.29e-6`` at ``12 x 9``, ``1.01e-5`` at ``40 x 30``, ``4.79e-4`` at
      ``2000 x 2000``). If an ill-conditioned ``float32`` problem or a tighter explicit
      ``threshold`` reaches an exact floating-point fixed point above tolerance, the solve
      reports ``Status.STALLED`` (``converged = False``) and refuses implicit tangents;
      callers requiring tighter residuals should evaluate in ``float64`` under
      ``jax.enable_x64(True)`` or pass a wider explicit ``threshold``.
    - Because :func:`substrax.solver.guard_unconverged_tangents` scales tangents by
      ``NaN`` on unsuccessful lanes, masking a batched loss only on the output
      (``jnp.where(res.converged, loss, 0.0)``) still yields ``0.0 * NaN = NaN`` for
      parameters shared across lanes; detach refused-lane inputs before the solve using
      the input-side ``double-where`` pattern
      ``jnp.where(lane_ok, param, jax.lax.stop_gradient(param))``.

    Solver parameterization and scaling:
    - ``max_iter`` defaults to ``10_000`` to cover small relative temperatures;
    - ``regularization=None`` selects the detached relative temperature
      ``0.05 * stop_gradient(std(cost))`` over finite cost entries (or
      ``regularization * stop_gradient(std(cost))`` when ``relative_regularization=True``),
      while also accepting traced 0-D JAX arrays under ``jax.jit`` and ``jax.grad``;
    - the implicit solve uses the symmetric column-side Schur complement with an
      active-column mean-gauge projection, Jacobi diagonal preconditioning, zero ridge,
      exact radix-2 right-hand-side rescaling, and a unit-roundoff pure-relative CG
      tolerance;
    - unequal positive marginal totals rescale ``a`` to ``sum(b)``.

    Note:
        Returns :class:`SinkhornResult` carrying a 2D ``(n, m)`` or 3D ``(batch, n, m)``
        coupling tensor rather than a scalar summary, so it is not registered as a
        scalar metric in ``MetricRegistry``.

    Args:
        cost: Pairwise cost matrix of shape ``(n, m)`` or ``(batch, n, m)``.
        a: Optional non-negative source marginal of shape ``(n,)`` (or ``(batch, n)``
            when ``cost`` is 3D). Defaults to uniform ``1 / n``.
        b: Optional non-negative target marginal of shape ``(m,)`` (or ``(batch, m)``
            when ``cost`` is 3D). Defaults to uniform ``1 / m``.
        regularization: Positive entropic temperature ``eps`` (0-D scalar or traced
            :class:`jax.Array`), or ``None`` to use ``0.05 * stop_gradient(std(cost))``.
        relative_regularization: If ``True``, scale ``regularization`` (defaulting to
            ``0.05`` when ``None``) by ``stop_gradient(std(cost))`` per 2D problem.
        max_iter: Maximum number of log-domain Sinkhorn dual iterations.
        threshold: Optional non-negative mass-relative L1 row-marginal error stopping
            tolerance (stops when ``||P 1 - target_a||_1 <= threshold * sum(target_a)`` or
            when dual potentials reach a floating-point stall). When ``None``, defaults to
            ``max(1e-6, (2 * (n + m) + 30) * u)`` for unit roundoff ``u``.

    Returns:
        :class:`SinkhornResult` ``(plan, marginal_error, converged, status)``, preserving
        ``float64`` when ``jax.enable_x64(True)`` is active.

    Raises:
        TypeError: If ``regularization``, ``max_iter``, or ``threshold`` is non-numeric
            or boolean, or if ``max_iter`` / ``threshold`` is traced.
        ValueError: If concrete ``regularization <= 0``, ``max_iter <= 0``,
            ``threshold < 0``, ``cost`` is not a non-empty 2D or 3D tensor, or concrete
            ``a`` / ``b`` have incompatible shape, non-finite entries, or negative values.
    """
    raw_reg, max_iter_i, thresh_opt = _validate_sinkhorn_hyperparameters(
        regularization, max_iter, threshold
    )
    use_relative = relative_regularization or (regularization is None)
    cost_arr, raw_a, raw_b, base_eps, dtype = _cast_sinkhorn_tensors(cost, a, b, raw_reg)

    if cost_arr.ndim == _COST_MATRIX_NDIM:
        n_rows, n_cols = cost_arr.shape
        if n_rows == 0 or n_cols == 0:
            msg = f"cost axes must be non-empty, got shape {cost_arr.shape}"
            raise ValueError(msg)
        thresh_f = (
            _default_sinkhorn_threshold(n_rows, n_cols, dtype) if thresh_opt is None else thresh_opt
        )
        a_2d = (
            None
            if raw_a is None
            else _validate_sinkhorn_marginal(
                raw_a, name="a", expected_shapes={(n_rows,)}, dtype=dtype
            )
        )
        b_2d = (
            None
            if raw_b is None
            else _validate_sinkhorn_marginal(
                raw_b, name="b", expected_shapes={(n_cols,)}, dtype=dtype
            )
        )
        return _sinkhorn_plan_single(
            cost_arr,
            a_2d,
            b_2d,
            base_eps=base_eps,
            relative_regularization=use_relative,
            max_iter=max_iter_i,
            threshold=thresh_f,
        )

    if cost_arr.ndim == _BATCHED_COST_NDIM:
        batch_size, n_rows, n_cols = cost_arr.shape
        if n_rows == 0 or n_cols == 0:
            msg = f"cost axes must be non-empty, got shape {cost_arr.shape}"
            raise ValueError(msg)
        thresh_f = (
            _default_sinkhorn_threshold(n_rows, n_cols, dtype) if thresh_opt is None else thresh_opt
        )
        a_3d = (
            None
            if raw_a is None
            else jnp.broadcast_to(
                _validate_sinkhorn_marginal(
                    raw_a,
                    name="a",
                    expected_shapes={(n_rows,), (batch_size, n_rows)},
                    dtype=dtype,
                ),
                (batch_size, n_rows),
            )
        )
        b_3d = (
            None
            if raw_b is None
            else jnp.broadcast_to(
                _validate_sinkhorn_marginal(
                    raw_b,
                    name="b",
                    expected_shapes={(n_cols,), (batch_size, n_cols)},
                    dtype=dtype,
                ),
                (batch_size, n_cols),
            )
        )
        in_axes = (0, None if a_3d is None else 0, None if b_3d is None else 0)
        return jax.vmap(
            lambda c_i, a_i, b_i: _sinkhorn_plan_single(
                c_i,
                a_i,
                b_i,
                base_eps=base_eps,
                relative_regularization=use_relative,
                max_iter=max_iter_i,
                threshold=thresh_f,
            ),
            in_axes=in_axes,
        )(cost_arr, a_3d, b_3d)

    msg = f"cost must be 2D (n, m) or 3D (batch, n, m), got shape {cost_arr.shape}"
    raise ValueError(msg)


def sinkhorn_divergence(  # noqa: DOC503  # TypeError raised via validate_scalar_numeric
    x: ArrayLike,
    y: ArrayLike,
    *,
    regularization: ArrayLike = 0.1,
    max_iter: int = 1000,
    threshold: float = 1e-4,
) -> jax.Array:
    """Debiased Sinkhorn divergence between two point clouds (Feydy et al. 2019).

    ``S_eps(x, y) = OT_eps(x, y) - (OT_eps(x, x) + OT_eps(y, y)) / 2`` with ``OT_eps`` the
    entropic optimal transport objective under squared Euclidean cost and uniform weights
    (Genevay et al. 2018; Feydy et al. 2019, whose Theorem 1 makes it positive, zero only for
    equal clouds, and convex). Sinkhorn runs in the log domain until the marginal error is
    below ``threshold``; the gradient comes from the dual potentials, so ``jax.grad`` and
    ``jax.jit`` both hold and the memory does not grow with the iterations.

    Note:
        Direction: LOWER (0.0 = identical distributions).
        Range: [0, inf).
        Symmetric. Differentiable.
        Debiased: ``S(x,x) = 0``.

    Args:
        x: First sample matrix (n_samples, n_features).
        y: Second sample matrix (n_samples, n_features).
        regularization: The entropic regularization ``eps``, in the cost's units.
        max_iter: Most Sinkhorn updates per transport problem.
        threshold: L1 error of the row marginal at which Sinkhorn stops.

    Returns:
        Sinkhorn divergence as a scalar value, preserving ``float64`` when
        ``jax.enable_x64(True)`` is active.

    Raises:
        TypeError: If ``regularization`` is non-numeric or boolean.
        ValueError: If concrete ``regularization <= 0``.
    """
    eager_reg, raw_reg = validate_scalar_numeric(
        regularization, name="regularization", allow_traced=True
    )
    if eager_reg is not None and (not math.isfinite(eager_reg) or eager_reg <= 0.0):
        msg = f"regularization must be finite and positive, got {regularization}"
        raise ValueError(msg)
    raw_x = jnp.atleast_1d(jnp.asarray(x))
    raw_y = jnp.atleast_1d(jnp.asarray(y))
    dtype_inputs: list[jax.Array] = [raw_x, raw_y]
    if jnp.issubdtype(raw_reg.dtype, jnp.floating):
        dtype_inputs.append(raw_reg)
    dtype = jnp.result_type(*dtype_inputs, 0.0)
    x_arr = raw_x if raw_x.dtype == dtype else raw_x.astype(dtype)
    y_arr = raw_y if raw_y.dtype == dtype else raw_y.astype(dtype)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]
    if y_arr.ndim == 1:
        y_arr = y_arr[:, None]
    eps_arr = raw_reg.astype(dtype)
    solve = functools.partial(_entropic_ot, epsilon=eps_arr, max_iter=max_iter, threshold=threshold)
    return solve(x_arr, y_arr) - 0.5 * (solve(x_arr, x_arr) + solve(y_arr, y_arr))


# The number of directions: the Monte Carlo error of the average over directions falls as
# L^(-1/2), about 3 % relative at 256 on a 10-dimensional Gaussian pair.
SLICED_WASSERSTEIN_PROJECTIONS = 256


def sliced_wasserstein(
    x: ArrayLike,
    y: ArrayLike,
    *,
    key: jax.Array,
    num_projections: int = SLICED_WASSERSTEIN_PROJECTIONS,
    p: float = 2.0,
) -> jax.Array:
    """Sliced Wasserstein distance ``SW_p = (E_theta[W_p^p(theta_# x, theta_# y)])^(1/p)``.

    Both sample sets are projected onto ``num_projections`` directions drawn uniformly on the
    unit sphere; along each direction the exact one-dimensional ``W_p^p`` is the mean of the
    ``p``-th powers of the sorted differences, and the average over directions is taken before
    the ``1/p`` root (Bonneel et al. 2015; Nadjahi et al. 2020, eq. 5; POT's
    ``sliced_wasserstein_distance``).

    Note:
        Direction: LOWER (0.0 = identical distributions).
        Range: [0, inf).
        Symmetric. With a fixed set of directions the value is a pseudometric: two
        distributions that agree along every drawn direction are at distance 0.

    Args:
        x: First sample matrix (n_samples, n_features), or a vector of scalar samples.
        y: Second sample matrix with the same number of samples and features.
        key: Single JAX PRNG key used to draw random directions. There is no default:
            a fixed direction set would bias every estimate the same way.
        num_projections: Number of random directions.
        p: Order of the Wasserstein distance.

    Returns:
        The sliced Wasserstein distance as a scalar.

    Raises:
        ValueError: If ``x`` and ``y`` hold different numbers of samples.
    """
    directions_key = require_key(key, name="key")
    x_arr = jnp.asarray(x)
    y_arr = jnp.asarray(y)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]
    if y_arr.ndim == 1:
        y_arr = y_arr[:, None]
    if x_arr.shape[0] != y_arr.shape[0]:
        msg = (
            "sliced_wasserstein needs the same number of samples in x and y, "
            f"got {x_arr.shape[0]} and {y_arr.shape[0]}"
        )
        raise ValueError(msg)

    directions = jax.random.normal(directions_key, (num_projections, x_arr.shape[1]))
    directions = directions / jnp.linalg.norm(directions, axis=1, keepdims=True)

    # (n_samples, d) @ (d, num_projections): every projection at once, each column sorted.
    proj_x = jnp.sort(x_arr @ directions.T, axis=0)
    proj_y = jnp.sort(y_arr @ directions.T, axis=0)
    return safe_root(jnp.mean(jnp.abs(proj_x - proj_y) ** p), order=p)


# The registry's fixed projection set: the registry calls metrics as ``fn(predictions,
# targets)``, and a fixed set keeps values from different suite runs comparable.
SLICED_WASSERSTEIN_REGISTRY_SEED = 0


def registry_sliced_wasserstein(x: ArrayLike, y: ArrayLike) -> jax.Array:
    """``sliced_wasserstein`` over the registry's fixed projection set.

    The directions come from ``SLICED_WASSERSTEIN_REGISTRY_SEED``, the same in every call, so a
    suite compares like with like; over a fixed set the value is a pseudometric.

    Args:
        x: First sample matrix (n_samples, n_features).
        y: Second sample matrix with the same shape.

    Returns:
        The sliced Wasserstein distance as a scalar.
    """
    return sliced_wasserstein(x, y, key=jax.random.key(SLICED_WASSERSTEIN_REGISTRY_SEED))


def bregman_divergence(
    x: ArrayLike,
    y: ArrayLike,
    *,
    generator: Callable[[jax.Array], jax.Array],
    generator_grad: Callable[[jax.Array], jax.Array] | None = None,
) -> jax.Array:
    """Bregman divergence with arbitrary convex generator.

    ``D_psi(x, y) = psi(x) - psi(y) - <grad_psi(y), x - y>``.
    Unifies squared Euclidean, KL, Itakura-Saito, and Mahalanobis.

    Note:
        Direction: LOWER (0.0 = identical points).
        Range: [0, inf).
        Not symmetric in general.

    Args:
        x: First point or batch.
        y: Second point or batch.
        generator: Strictly convex differentiable function psi.
        generator_grad: Gradient of generator. If None, computed
            via ``jax.grad(generator)``.

    Returns:
        Bregman divergence as a scalar value.
    """
    x_arr = jnp.asarray(x).ravel()
    y_arr = jnp.asarray(y).ravel()

    if generator_grad is None:
        generator_grad = jax.grad(generator)

    psi_x = generator(x_arr)
    psi_y = generator(y_arr)
    grad_y = generator_grad(y_arr)
    diff = x_arr - y_arr

    return psi_x - psi_y - jnp.dot(grad_y, diff)


def kolmogorov_smirnov_distance(a: ArrayLike, b: ArrayLike) -> jax.Array:
    """Kolmogorov-Smirnov distance between two samples.

    The largest absolute gap between the two empirical CDFs, evaluated at every
    observed value. Both inputs are flattened; duplicates do not change the
    maximum gap, which keeps the function free of ``jnp.unique`` and traceable.

    Note:
        Direction: LOWER (0.0 = identical empirical distributions).
        Range: [0, 1].

    Args:
        a: Samples from the first distribution, any shape.
        b: Samples from the second distribution, any shape.

    Returns:
        Scalar KS distance as a JAX array.
    """
    first = jnp.sort(jnp.asarray(a).reshape(-1))
    second = jnp.sort(jnp.asarray(b).reshape(-1))
    grid = jnp.sort(jnp.concatenate([first, second]))
    first_cdf = jnp.searchsorted(first, grid, side="right") / first.shape[0]
    second_cdf = jnp.searchsorted(second, grid, side="right") / second.shape[0]
    return jnp.max(jnp.abs(first_cdf - second_cdf))
