"""Shared eager scalar extraction helpers for parameter validation."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike


def _is_numeric_dtype(dtype: jax.typing.DTypeLike) -> bool:
    """Return whether ``dtype`` is an integer or floating scalar dtype (excluding bool)."""
    return bool(jnp.issubdtype(dtype, jnp.integer) or jnp.issubdtype(dtype, jnp.floating))


def _extract_jax_scalar_float(value: jax.Array) -> float | None:
    """Extract a Python ``float`` from a concrete 0-D numeric :class:`jax.Array`."""
    if value.ndim != 0 or not _is_numeric_dtype(value.dtype):
        return None
    try:
        return float(value)
    except jax.errors.ConcretizationTypeError:
        return None


def eager_scalar_float(value: ArrayLike) -> float | None:
    """Extract a Python ``float`` from a concrete numeric scalar or 0-D array.

    Inspects Python scalars, NumPy/``ml_dtypes`` ``np.generic`` scalars, 0-D NumPy
    arrays, and concrete 0-D :class:`jax.Array` values, returning ``None`` for JAX
    tracers (inside ``jax.jit``, ``jax.vmap``, or ``jax.grad``), booleans, and
    non-scalar arrays.

    Args:
        value: Candidate scalar or array-like parameter.

    Returns:
        Extracted Python ``float`` for concrete numeric scalars, or ``None``.
    """
    if isinstance(value, bool | np.bool_):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, np.generic) and _is_numeric_dtype(value.dtype):
        return float(value)
    if isinstance(value, np.ndarray) and value.ndim == 0 and _is_numeric_dtype(value.dtype):
        return float(value.item())
    if isinstance(value, jax.Array):
        return _extract_jax_scalar_float(value)
    return None


def validate_scalar_numeric(
    value: ArrayLike,
    *,
    name: str,
    allow_traced: bool = True,
) -> tuple[float | None, jax.Array]:
    """Validate that ``value`` is a 0-D non-boolean numeric scalar or JAX array.

    Args:
        value: Candidate scalar hyperparameter.
        name: Parameter name used in ``TypeError`` and ``ValueError`` diagnostics.
        allow_traced: Whether traced 0-D :class:`jax.Array` values are permitted.
            When ``False``, passing a JAX tracer raises ``TypeError`` instructing
            the caller to mark ``name`` in ``static_argnames``.

    Returns:
        Tuple ``(eager_float, raw_array)`` where ``eager_float`` is extracted for
        all concrete numeric scalars (including concrete 0-D :class:`jax.Array`
        instances) and ``None`` only for traced arrays when ``allow_traced=True``.

    Raises:
        TypeError: If ``value`` has boolean dtype, is non-numeric, or is traced
            when ``allow_traced=False``.
        ValueError: If ``value`` has ``ndim != 0``.
    """
    if isinstance(value, str | bytes):
        raise TypeError(f"{name} must be a numeric scalar, got {type(value).__name__}")
    raw = jnp.asarray(value)
    if raw.dtype == jnp.bool_ or not _is_numeric_dtype(raw.dtype):
        raise TypeError(f"{name} must be a numeric scalar, got {raw.dtype}")
    if raw.ndim != 0:
        raise ValueError(f"{name} must be a scalar (0-D), got shape {raw.shape}")
    eager = eager_scalar_float(value)
    if eager is None and not allow_traced:
        raise TypeError(
            f"{name} must be a concrete static scalar; when wrapping with jax.jit, "
            f"pass static_argnames=({name!r},)."
        )
    return eager, raw


def _format_bound_error(
    name: str,
    value: ArrayLike,
    *,
    is_traced: bool = False,
    lower: float | None,
    lower_inclusive: bool,
    upper: float | None,
    upper_inclusive: bool,
    require_finite: bool,
) -> str:
    """Build a descriptive ``ValueError`` message for a failed scalar bound check."""
    parts: list[str] = []
    if require_finite:
        parts.append("finite")
    if lower is not None and upper is not None:
        left = "[" if lower_inclusive else "("
        right = "]" if upper_inclusive else ")"
        parts.append(f"in {left}{lower}, {upper}{right}")
    elif lower is not None:
        if lower == 0.0:
            parts.append("non-negative" if lower_inclusive else "positive")
        else:
            op = ">=" if lower_inclusive else ">"
            parts.append(f"{op} {lower}")
    elif upper is not None:
        op = "<=" if upper_inclusive else "<"
        parts.append(f"{op} {upper}")
    requirement = " and ".join(parts) if parts else "valid"
    if is_traced:
        return f"{name} must be {requirement}, got a value that violates the bound under an eager transform"
    return f"{name} must be {requirement}, got {value!r}"


def _violates_python_bound(
    eager: float,
    *,
    lower: float | None,
    upper: float | None,
    inclusive: tuple[bool, bool],
    require_finite: bool,
    allow_nan: bool,
) -> bool:
    """Evaluate scalar bound predicates on a concrete Python ``float``."""
    lower_inc, upper_inc = inclusive
    if require_finite and not math.isfinite(eager):
        return True
    if math.isnan(eager):
        return not allow_nan and (lower is not None or upper is not None)
    low_bad = lower is not None and (eager < lower if lower_inc else eager <= lower)
    high_bad = upper is not None and (eager > upper if upper_inc else eager >= upper)
    return low_bad or high_bad


def _eval_concrete_bool(expr: jax.Array) -> bool | None:
    """Evaluate a 0-D JAX boolean expression if concrete (e.g. eager AD tracer), else ``None``."""
    try:
        return bool(expr)
    except jax.errors.TracerBoolConversionError:
        return None


def _violates_traced_bound(
    raw: jax.Array,
    *,
    lower: float | None,
    upper: float | None,
    inclusive: tuple[bool, bool],
    require_finite: bool,
    allow_nan: bool,
) -> bool:
    """Evaluate scalar bound predicates on a JAX array via ``TracerBoolConversionError`` fallback.

    Under eager :func:`jax.grad` and :func:`jax.jvp`, ``eager_scalar_float`` returns ``None``
    because ``float(tracer)`` refuses to drop tangents, whereas boolean comparisons on the primal
    carry a ``float0`` tangent and succeed via ``bool(...)``. Under :func:`jax.jit` or
    :func:`jax.vmap`, ``bool(...)`` raises :class:`jax.errors.TracerBoolConversionError` and this
    helper returns ``False`` so tracing succeeds.
    """
    lower_inc, upper_inc = inclusive
    cmp_val = raw if jnp.issubdtype(raw.dtype, jnp.floating) else raw.astype(jnp.float32)
    checks: list[jax.Array] = []
    if require_finite:
        checks.append(~jnp.isfinite(cmp_val))
    elif not allow_nan and (lower is not None or upper is not None):
        checks.append(jnp.isnan(cmp_val))
    if lower is not None:
        lo = jnp.asarray(lower, dtype=cmp_val.dtype)
        checks.append(cmp_val < lo if lower_inc else cmp_val <= lo)
    if upper is not None:
        hi = jnp.asarray(upper, dtype=cmp_val.dtype)
        checks.append(cmp_val > hi if upper_inc else cmp_val >= hi)
    if not checks:
        return False
    combined = checks[0] if len(checks) == 1 else jnp.any(jnp.stack(checks))
    verdict = _eval_concrete_bool(combined)
    return bool(verdict) if verdict is not None else False


def validate_scalar_bound(  # noqa: DOC503  # TypeError raised via validate_scalar_numeric
    value: ArrayLike,
    *,
    name: str,
    lower: float | None = None,
    upper: float | None = None,
    inclusive: tuple[bool, bool] = (True, True),
    require_finite: bool = False,
    allow_nan: bool = False,
    allow_traced: bool = True,
) -> tuple[float | None, jax.Array]:
    """Validate that ``value`` is a 0-D numeric scalar satisfying concrete bounds.

    Enforces bounds on Python/NumPy scalars, concrete JAX arrays, and eager AD tracers
    (under :func:`jax.grad`, :func:`jax.jvp`, :func:`jax.vjp`, :func:`jax.linearize`,
    :func:`jax.hessian`, :func:`jax.jacfwd`, and :func:`jax.jacrev`) via a ``bool(...)`` /
    :class:`jax.errors.TracerBoolConversionError` fallback, while leaving abstract tracers
    (under :func:`jax.jit`, :func:`jax.vmap`, and :func:`jax.lax.scan`) to trace without
    host-sync errors when ``allow_traced=True``. Follows the bound-pair convention of
    ``sklearn.utils.validation.check_scalar``.

    Args:
        value: Candidate scalar hyperparameter.
        name: Parameter name used in diagnostics.
        lower: Optional lower bound.
        upper: Optional upper bound.
        inclusive: Pair ``(lower_inclusive, upper_inclusive)`` controlling ``>=``/``>`` and
            ``<=``/``<`` boundary checks (default ``(True, True)``).
        require_finite: If ``True`` reject ``NaN`` and ``±inf`` concrete values.
        allow_nan: If ``True`` permit ``NaN`` to pass bound checks (ignored when
            ``require_finite=True``).
        allow_traced: Whether traced 0-D :class:`jax.Array` values are permitted.

    Returns:
        Tuple ``(eager_float, raw_array)`` from :func:`validate_scalar_numeric`.

    Raises:
        TypeError: If ``value`` is non-numeric, boolean, or traced with ``allow_traced=False``.
        ValueError: If ``value`` is not 0-D or violates the requested concrete bounds.
    """
    eager, raw = validate_scalar_numeric(value, name=name, allow_traced=allow_traced)
    if eager is not None:
        violated = _violates_python_bound(
            eager,
            lower=lower,
            upper=upper,
            inclusive=inclusive,
            require_finite=require_finite,
            allow_nan=allow_nan,
        )
    else:
        violated = _violates_traced_bound(
            raw,
            lower=lower,
            upper=upper,
            inclusive=inclusive,
            require_finite=require_finite,
            allow_nan=allow_nan,
        )
    if violated:
        lower_inc, upper_inc = inclusive
        raise ValueError(
            _format_bound_error(
                name,
                value,
                is_traced=eager is None,
                lower=lower,
                lower_inclusive=lower_inc,
                upper=upper,
                upper_inclusive=upper_inc,
                require_finite=require_finite,
            )
        )
    return eager, raw
