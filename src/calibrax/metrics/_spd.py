"""Differentiable symmetric positive-definite (SPD) matrix functions with degenerate-safe AD.

All three spectral operators (``matrix_sqrtm``, ``matrix_inv_sqrtm``, ``matrix_log_spd``)
evaluate ``U diag(f(max(lambda, eps))) U^T`` in one matrix multiply on the value path from a
single ``stop_gradient`` eigendecomposition, and compute arbitrary-order derivatives via a
two-stage ``jax.lax.custom_linear_solve`` decomposition sharing that same eigendecomposition:

1. **Riesz spectral projector** ``P_+(A)``: analytic away from the floor kink
   (``lambda_i != eps``) even when active or floored eigenvalues are repeated. Its Fréchet
   derivative satisfies the symmetric positive-definite commutator system
   ``P H P + Q H Q + P (A H - H A) Q - Q (A H - H A) P = P dA Q + Q dA P`` (``Q = I - P``).
2. **Well-conditioned interior operator** ``f(M)`` on ``M = P A P + alpha Q`` where
   ``alpha`` is the stopped maximum active eigenvalue (or ``1.0`` when all modes are
   floored), so ``kappa(M) <= kappa(A_+)`` and ``f(eps)`` never multiplies float32
   ``Q``-subspace rounding noise. The differentiated expression ``P f(M) P + f(eps) Q`` is an
   exact identity independent of ``alpha`` to all derivative orders.

Because every ``jax.lax.custom_linear_solve`` satisfies ``matvec(solve(matvec, b)) == b``
identically, first-, second-, and higher-order forward- and reverse-mode derivatives are
exact away from the kink (including repeated active, repeated floored, and mixed
active/floored spectra), remain finite at the kink, and execute under
``jax.numpy_dtype_promotion("strict")``, ``jax.debug_nans(True)``, and
``jax.debug_infs(True)`` with at most one ``syevd`` call.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm as _expm
from jax.typing import ArrayLike
from substrax.math import working_float_dtype


_DEFAULT_EPS = 1e-8
_ARCTANH_SERIES_CUTOFF = 1e-3
_ARCTANH_DIRECT_CUTOFF = 0.5
_SpectralKind = Literal["sqrt", "inv_sqrt", "log"]


def _validate_square_matrix(arr: jax.Array, name: str) -> None:
    """Validate that input has at least 2 dimensions and square trailing axes."""
    if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:  # noqa: PLR2004
        msg = f"{name} requires square matrices with shape (..., d, d), got {arr.shape}"
        raise ValueError(msg)


def _symmetrize(mat: jax.Array) -> jax.Array:
    """Project a square matrix (or batch of square matrices) onto the symmetric subspace."""
    return 0.5 * (mat + jnp.swapaxes(mat, -1, -2))


def _spectral_apply(eigvecs: jax.Array, kernel: jax.Array, rhs: jax.Array) -> jax.Array:
    """Apply a symmetric spectral Hadamard kernel ``U (K * (U^T R U)) U^T`` batch-safely."""
    eigvecs_t = jnp.swapaxes(eigvecs, -1, -2)
    return eigvecs @ (kernel * (eigvecs_t @ rhs @ eigvecs)) @ eigvecs_t


@functools.partial(jax.custom_jvp, nondiff_argnums=(3,))
def _spd_active_projector(
    sym_mat: jax.Array, raw_vals: jax.Array, eigvecs: jax.Array, eps: float
) -> jax.Array:
    """Orthogonal Riesz spectral projector ``P_+`` onto eigenvalues strictly above ``eps``."""
    dtype = sym_mat.dtype
    active = raw_vals > eps
    all_active = jnp.all(active, axis=-1, keepdims=True)[..., None]
    eye = jnp.eye(sym_mat.shape[-1], dtype=dtype)
    p_proj = (eigvecs * active.astype(dtype)[..., None, :]) @ jnp.swapaxes(eigvecs, -1, -2)
    return jnp.where(all_active, eye, p_proj)


@_spd_active_projector.defjvp
def _spd_active_projector_jvp(
    eps: float,
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Arbitrary-order JVP of ``P_+(A)`` via the exact SPD commutator solve."""
    sym_mat, raw_vals, eigvecs = primals
    ds, _, _ = tangents
    dtype = sym_mat.dtype
    active = raw_vals > eps
    eye = jnp.eye(sym_mat.shape[-1], dtype=dtype)
    p = _spd_active_projector(sym_mat, raw_vals, eigvecs, eps)
    q = eye - p

    # Block eigenvalues in the eigenbasis of A: 1 on (++, --) and |lambda_i - lambda_j| > 0
    # on (+-, -+). Zero-gap pairs within a cluster stay in same_block with kernel 1 and
    # zero RHS, avoiding division by small gaps even at repeated eigenvalues or the kink.
    same_block = (active[..., :, None] & active[..., None, :]) | (
        (~active[..., :, None]) & (~active[..., None, :])
    )
    abs_gap = jnp.abs(raw_vals[..., :, None] - raw_vals[..., None, :])
    one = jnp.ones((), dtype=dtype)
    safe_gap = jnp.where(same_block, one, abs_gap)
    inv_kernel = jnp.where(same_block, one, one / safe_gap)

    def _commutator_matvec(h: jax.Array) -> jax.Array:
        comm = sym_mat @ h - h @ sym_mat
        return p @ h @ p + q @ h @ q + p @ comm @ q - q @ comm @ p

    rhs = p @ ds @ q + q @ ds @ p
    dp = jax.lax.custom_linear_solve(
        _commutator_matvec,
        rhs,
        solve=lambda _mv, r: _spectral_apply(eigvecs, inv_kernel, r),
        symmetric=True,
    )
    return p, dp


@jax.custom_jvp
def _interior_sqrt(m_mat: jax.Array, eigvals: jax.Array, eigvecs: jax.Array) -> jax.Array:
    """Smooth interior SPD square root sharing precomputed ``eigh`` of ``m_mat``."""
    del m_mat
    return (eigvecs * jnp.sqrt(eigvals)[..., None, :]) @ jnp.swapaxes(eigvecs, -1, -2)


@_interior_sqrt.defjvp
def _interior_sqrt_jvp(
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Arbitrary-order JVP solving ``X @ dX + dX @ X = dM`` on strictly PD ``M``."""
    m_mat, eigvals, eigvecs = primals
    dm, _, _ = tangents
    ds = _symmetrize(dm)
    sqrt_vals = jnp.sqrt(eigvals)
    x = _interior_sqrt(m_mat, eigvals, eigvecs)
    kernel = 1.0 / (sqrt_vals[..., :, None] + sqrt_vals[..., None, :])
    dx = jax.lax.custom_linear_solve(
        lambda h: x @ h + h @ x,
        ds,
        solve=lambda _mv, rhs: _spectral_apply(eigvecs, kernel, rhs),
        symmetric=True,
    )
    return x, dx


@jax.custom_jvp
def _interior_inv_sqrt(m_mat: jax.Array, eigvals: jax.Array, eigvecs: jax.Array) -> jax.Array:
    """Smooth interior SPD inverse square root sharing precomputed ``eigh`` of ``m_mat``."""
    del m_mat
    return (eigvecs * (1.0 / jnp.sqrt(eigvals))[..., None, :]) @ jnp.swapaxes(eigvecs, -1, -2)


@_interior_inv_sqrt.defjvp
def _interior_inv_sqrt_jvp(
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Arbitrary-order JVP solving ``S @ dY + dY @ S = -Y @ dM @ Y`` with ``S = M^{1/2}``."""
    m_mat, eigvals, eigvecs = primals
    dm, _, _ = tangents
    ds = _symmetrize(dm)
    sqrt_vals = jnp.sqrt(eigvals)
    y = _interior_inv_sqrt(m_mat, eigvals, eigvecs)
    sqrt_m = _interior_sqrt(m_mat, eigvals, eigvecs)
    kernel = 1.0 / (sqrt_vals[..., :, None] + sqrt_vals[..., None, :])
    rhs = _symmetrize(-(y @ ds @ y))
    dy = jax.lax.custom_linear_solve(
        lambda h: sqrt_m @ h + h @ sqrt_m,
        rhs,
        solve=lambda _mv, r: _spectral_apply(eigvecs, kernel, r),
        symmetric=True,
    )
    return y, dy


@jax.custom_jvp
def _interior_log(m_mat: jax.Array, eigvals: jax.Array, eigvecs: jax.Array) -> jax.Array:
    """Smooth interior SPD matrix logarithm sharing precomputed ``eigh`` of ``m_mat``."""
    del m_mat
    return (eigvecs * jnp.log(eigvals)[..., None, :]) @ jnp.swapaxes(eigvecs, -1, -2)


@_interior_log.defjvp
def _interior_log_jvp(
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Arbitrary-order JVP inverting ``D(expm)(L)[dL] = dM`` on strictly PD ``M``."""
    m_mat, eigvals, eigvecs = primals
    dm, _, _ = tangents
    ds = _symmetrize(dm)
    dtype = m_mat.dtype
    log_e = jnp.log(eigvals)
    log_m = _interior_log(m_mat, eigvals, eigvecs)
    eig_diff = eigvals[..., :, None] - eigvals[..., None, :]
    eig_sum = eigvals[..., :, None] + eigvals[..., None, :]
    t = eig_diff / eig_sum
    abs_t = jnp.abs(t)
    small = abs_t < _ARCTANH_SERIES_CUTOFF
    wide = abs_t >= _ARCTANH_DIRECT_CUTOFF
    mid = (~small) & (~wide)
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    t2 = t * t
    poly = 1.0 + t2 * ((1.0 / 3.0) + t2 * ((1.0 / 5.0) + t2 * (1.0 / 7.0)))
    t_mid = jnp.where(mid, t, zero)
    t_mid_safe = jnp.where(mid, t, one)
    phi_mid = (2.0 * jnp.arctanh(t_mid) / t_mid_safe) / eig_sum
    phi_small = (2.0 * poly) / eig_sum
    diff_safe = jnp.where(wide, eig_diff, one)
    phi_wide = (log_e[..., :, None] - log_e[..., None, :]) / diff_safe
    kernel = jnp.where(small, phi_small, jnp.where(wide, phi_wide, phi_mid))

    def _expm_jvp(h: jax.Array) -> jax.Array:
        return jax.jvp(_expm, (log_m,), (h,))[1]

    dlog = jax.lax.custom_linear_solve(
        _expm_jvp,
        ds,
        solve=lambda _mv, rhs: _spectral_apply(eigvecs, kernel, rhs),
        symmetric=True,
    )
    return log_m, dlog


_SCALAR_FN: dict[_SpectralKind, Callable[[jax.Array], jax.Array]] = {
    "sqrt": jnp.sqrt,
    "inv_sqrt": lambda x: 1.0 / jnp.sqrt(x),
    "log": jnp.log,
}

_INTERIOR_OP: dict[_SpectralKind, Callable[[jax.Array, jax.Array, jax.Array], jax.Array]] = {
    "sqrt": _interior_sqrt,
    "inv_sqrt": _interior_inv_sqrt,
    "log": _interior_log,
}


def _structured_floored_spectral(
    sym_mat: jax.Array,
    raw_vals: jax.Array,
    eigvecs: jax.Array,
    eps: float,
    kind: _SpectralKind,
) -> jax.Array:
    """Differentiable ``P f(M) P + f(eps) Q`` split used exclusively on tangent paths."""
    dtype = sym_mat.dtype
    active = raw_vals > eps
    one = jnp.ones((), dtype=dtype)
    has_active = jnp.any(active, axis=-1, keepdims=True)
    alpha = jnp.where(has_active, jnp.max(raw_vals, axis=-1, keepdims=True), one)
    m_vals = jnp.where(active, raw_vals, alpha)
    eye = jnp.eye(sym_mat.shape[-1], dtype=dtype)
    p = _spd_active_projector(sym_mat, raw_vals, eigvecs, eps)
    q = eye - p
    m_mat = p @ sym_mat @ p + alpha[..., None] * q
    f_eps = _SCALAR_FN[kind](jnp.asarray(eps, dtype=dtype))
    return p @ _INTERIOR_OP[kind](m_mat, m_vals, eigvecs) @ p + f_eps * q


@functools.partial(jax.custom_jvp, nondiff_argnums=(3, 4))
def _floored_spectral(
    sym_mat: jax.Array,
    raw_vals: jax.Array,
    eigvecs: jax.Array,
    eps: float,
    kind: _SpectralKind,
) -> jax.Array:
    """One-matmul primal ``U diag(f(max(lambda, eps))) U^T`` with structured higher-order JVP."""
    eps_arr = jnp.asarray(eps, dtype=sym_mat.dtype)
    scaled_vals = _SCALAR_FN[kind](jnp.maximum(raw_vals, eps_arr))
    return (eigvecs * scaled_vals[..., None, :]) @ jnp.swapaxes(eigvecs, -1, -2)


@_floored_spectral.defjvp
def _floored_spectral_jvp(
    eps: float,
    kind: _SpectralKind,
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Keep the cheap one-matmul primal while differentiating the exact Riesz-projector split."""
    sym_mat, raw_vals, eigvecs = primals
    ds, _, _ = tangents
    out = _floored_spectral(sym_mat, raw_vals, eigvecs, eps, kind)
    _, d_out = jax.jvp(
        lambda s: _structured_floored_spectral(s, raw_vals, eigvecs, eps, kind),
        (sym_mat,),
        (ds,),
    )
    return out, d_out


def _apply_spd_spectral(matrix: ArrayLike, eps: float, kind: _SpectralKind, name: str) -> jax.Array:
    """Validate, cast, run one ``stop_gradient`` ``eigh``, and apply ``_floored_spectral``."""
    arr = jnp.asarray(matrix)
    _validate_square_matrix(arr, name)
    dtype = working_float_dtype(arr)
    mat = arr if arr.dtype == dtype else arr.astype(dtype)
    sym_mat = _symmetrize(mat)
    raw_vals, eigvecs = jnp.linalg.eigh(jax.lax.stop_gradient(sym_mat))
    return _floored_spectral(sym_mat, raw_vals, eigvecs, float(eps), kind)


def matrix_sqrtm(  # noqa: DOC502  # ValueError raised via _validate_square_matrix
    matrix: ArrayLike, *, eps: float = _DEFAULT_EPS
) -> jax.Array:
    """Square root of a symmetric positive semi-definite matrix by eigendecomposition.

    Eigenvalues are floored at ``eps`` before the square root, keeping the result real and
    finite for covariance matrices that are only semi-definite in floating point while
    supporting exact arbitrary-order differentiation away from the ``lambda == eps`` kink
    (including repeated active, repeated floored, and mixed active/floored modes).

    Args:
        matrix: Symmetric positive semi-definite matrix with shape ``(..., d, d)``.
        eps: Floor applied to the eigenvalues.

    Returns:
        The matrix square root with shape ``(..., d, d)``.

    Raises:
        ValueError: If ``matrix`` does not have square trailing dimensions ``(..., d, d)``.
    """
    return _apply_spd_spectral(matrix, eps, "sqrt", "matrix_sqrtm")


def matrix_inv_sqrtm(  # noqa: DOC502  # ValueError raised via _validate_square_matrix
    matrix: ArrayLike, *, eps: float = _DEFAULT_EPS
) -> jax.Array:
    """Inverse square root ``A^{-1/2}`` of a symmetric positive-definite matrix.

    Eigenvalues are floored at ``eps``; exact arbitrary-order forward- and reverse-mode
    derivatives hold away from the ``lambda == eps`` kink across repeated active, repeated
    floored, and mixed active/floored modes.

    Args:
        matrix: Symmetric positive-definite matrix with shape ``(..., d, d)``.
        eps: Floor applied to the eigenvalues.

    Returns:
        The inverse matrix square root with shape ``(..., d, d)``.

    Raises:
        ValueError: If ``matrix`` does not have square trailing dimensions ``(..., d, d)``.
    """
    return _apply_spd_spectral(matrix, eps, "inv_sqrt", "matrix_inv_sqrtm")


def matrix_log_spd(  # noqa: DOC502  # ValueError raised via _validate_square_matrix
    matrix: ArrayLike, *, eps: float = _DEFAULT_EPS
) -> jax.Array:
    """Matrix logarithm ``log(A)`` of a symmetric positive-definite matrix.

    Eigenvalues are floored at ``eps`` via the differentiable Riesz spectral projector and
    inverted through a three-region Daleckii-Krein kernel (Taylor series for ``|t| < 1e-3``,
    ``arctanh(t)/t`` for ``1e-3 <= |t| < 0.5``, and direct ``(log λ_i - log λ_j) / (λ_i - λ_j)``
    for wide ratios ``|t| >= 0.5``), yielding exact arbitrary-order derivatives away from
    the ``lambda == eps`` kink.

    Args:
        matrix: Symmetric positive-definite matrix with shape ``(..., d, d)``.
        eps: Floor applied to the eigenvalues.

    Returns:
        The symmetric matrix logarithm with shape ``(..., d, d)``.

    Raises:
        ValueError: If ``matrix`` does not have square trailing dimensions ``(..., d, d)``.
    """
    return _apply_spd_spectral(matrix, eps, "log", "matrix_log_spd")


__all__ = [
    "matrix_inv_sqrtm",
    "matrix_log_spd",
    "matrix_sqrtm",
]
