"""Tests for shared scalar validation in calibrax.core."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from calibrax.core import (
    eager_scalar_float,
    validate_scalar_bound,
    validate_scalar_numeric,
)
from calibrax.metrics.functional import (
    bedroc,
    sinkhorn_divergence,
    unbalanced_sinkhorn_plan,
    uno_c_index,
)
from calibrax.statistics import alpha_investing, target_decoy_qvalues


class TestEagerScalarValidation:
    """Tests for eager_scalar_float and validate_scalar_numeric."""

    def test_extracts_python_numpy_and_concrete_jax_0d_scalars(self) -> None:
        assert eager_scalar_float(3) == 3.0
        assert eager_scalar_float(-0.25) == -0.25
        assert eager_scalar_float(np.int64(7)) == 7.0
        assert eager_scalar_float(np.float32(0.5)) == pytest.approx(0.5)
        assert eager_scalar_float(np.float64(1.25)) == 1.25
        assert eager_scalar_float(np.array(2.5, dtype=np.float32)) == pytest.approx(2.5)
        assert eager_scalar_float(np.array(-4, dtype=np.int32)) == -4.0
        assert eager_scalar_float(jnp.array(1.5, dtype=jnp.float32)) == pytest.approx(1.5)
        assert eager_scalar_float(jnp.array(-3, dtype=jnp.int32)) == -3.0
        bf16_scalar = np.asarray(0.5, dtype=jnp.bfloat16)[()]
        bf16_0d = np.asarray(0.5, dtype=jnp.bfloat16)
        assert eager_scalar_float(bf16_scalar) == pytest.approx(0.5)
        assert eager_scalar_float(bf16_0d) == pytest.approx(0.5)

    def test_returns_none_for_booleans_tracers_and_nd_arrays(self) -> None:
        assert eager_scalar_float(True) is None
        assert eager_scalar_float(False) is None
        assert eager_scalar_float(np.bool_(True)) is None
        assert eager_scalar_float(np.array(True, dtype=bool)) is None
        assert eager_scalar_float(jnp.array(True)) is None
        assert eager_scalar_float(np.array([1.0])) is None
        assert eager_scalar_float(jnp.array([1.0, 2.0])) is None
        assert eager_scalar_float("not_a_number") is None  # type: ignore[arg-type]

        seen: list[float | None] = []

        @jax.jit
        def _probe(x: jax.Array) -> jax.Array:
            seen.append(eager_scalar_float(x))
            return x + 1.0

        _probe(jnp.array(0.5))
        assert seen == [None]

    def test_validate_scalar_numeric_handles_traced_and_static_modes(self) -> None:
        for bad_bool in (
            True,
            False,
            np.bool_(True),
            np.array(False, dtype=bool),
            jnp.array(True),
        ):
            with pytest.raises(TypeError, match="param"):
                validate_scalar_numeric(bad_bool, name="param")
        for bad_nd in ([0.5], (0.5, 0.6), np.array([0.5]), jnp.array([0.5, 0.6])):
            with pytest.raises(ValueError, match="param"):
                validate_scalar_numeric(bad_nd, name="param")  # type: ignore[arg-type]

        eager_f, arr_f = validate_scalar_numeric(jnp.asarray(1.5), name="param")
        assert eager_f == pytest.approx(1.5)
        assert arr_f.ndim == 0

        vmapped = jax.jit(jax.vmap(lambda x: validate_scalar_numeric(x, name="param")[1]))(
            jnp.array([0.1, 0.2], dtype=jnp.float32)
        )
        np.testing.assert_allclose(np.asarray(vmapped), np.array([0.1, 0.2]), atol=1e-7)

        with pytest.raises(TypeError, match="static_argnames"):
            jax.jit(lambda x: validate_scalar_numeric(x, name="alpha", allow_traced=False)[1])(
                jnp.array(0.1, dtype=jnp.float32)
            )

    def test_validate_scalar_bound_enforces_under_eager_grad_jvp_and_skips_jit_vmap(
        self,
    ) -> None:
        """Bound checks reject bad scalars under eager, grad, and jvp, while tracing in jit/vmap."""
        # Valid concrete value passes and preserves derivatives.
        g_ok = jax.grad(
            lambda x: (
                validate_scalar_bound(
                    x, name="dt", lower=0.0, inclusive=(False, True), require_finite=True
                )[1]
                ** 2
            )
        )(jnp.asarray(2.0, dtype=jnp.float32))
        assert float(g_ok) == 4.0

        primal_ok, tangent_ok = jax.jvp(
            lambda x: (
                validate_scalar_bound(
                    x, name="dt", lower=0.0, inclusive=(False, True), require_finite=True
                )[1]
                ** 2
            ),
            (jnp.asarray(2.0, dtype=jnp.float32),),
            (jnp.asarray(1.0, dtype=jnp.float32),),
        )
        assert float(primal_ok) == 4.0
        assert float(tangent_ok) == 4.0

        # Invalid scalar raises ValueError under eager, eager grad, and eager jvp (incl. x64+strict).
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
            for bad in (
                jnp.asarray(-1.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(jnp.nan, dtype=jnp.float32),
                jnp.asarray(jnp.inf, dtype=jnp.float64),
            ):
                with pytest.raises(ValueError, match="dt"):
                    validate_scalar_bound(
                        bad, name="dt", lower=0.0, inclusive=(False, True), require_finite=True
                    )
                with pytest.raises(ValueError, match="dt"):
                    jax.grad(
                        lambda x: (
                            validate_scalar_bound(
                                x,
                                name="dt",
                                lower=0.0,
                                inclusive=(False, True),
                                require_finite=True,
                            )[1]
                            ** 2
                        )
                    )(bad)
                with pytest.raises(ValueError, match="dt"):
                    jax.jvp(
                        lambda x: (
                            validate_scalar_bound(
                                x,
                                name="dt",
                                lower=0.0,
                                inclusive=(False, True),
                                require_finite=True,
                            )[1]
                            ** 2
                        ),
                        (bad,),
                        (jnp.ones_like(bad),),
                    )

            # Upper-bound check under eager grad/jvp.
            with pytest.raises(ValueError, match="gamma"):
                jax.grad(
                    lambda x: validate_scalar_bound(
                        x,
                        name="gamma",
                        lower=0.0,
                        upper=1.0,
                        inclusive=(False, False),
                    )[1]
                )(jnp.asarray(1.0, dtype=jnp.float32))

            # allow_nan=True permits NaN while rejecting <= lower under eager grad.
            nan_f32 = jnp.asarray(jnp.nan, dtype=jnp.float32)
            _, nan_out = validate_scalar_bound(
                nan_f32, name="alpha", lower=0.0, inclusive=(False, True), allow_nan=True
            )
            assert bool(jnp.isnan(nan_out))
            with pytest.raises(ValueError, match="alpha"):
                jax.grad(
                    lambda x: validate_scalar_bound(
                        x, name="alpha", lower=0.0, inclusive=(False, True), allow_nan=True
                    )[1]
                )(jnp.asarray(0.0, dtype=jnp.float32))

        # Under jit and vmap, abstract tracers do not raise TracerBoolConversionError.
        jitted = jax.jit(
            lambda x: validate_scalar_bound(
                x, name="dt", lower=0.0, inclusive=(False, True), require_finite=True
            )[1]
        )
        assert float(jitted(jnp.asarray(-1.0, dtype=jnp.float32))) == -1.0

        vmapped = jax.vmap(
            lambda x: validate_scalar_bound(
                x, name="dt", lower=0.0, inclusive=(False, True), require_finite=True
            )[1]
        )(jnp.asarray([-1.0, 2.0], dtype=jnp.float32))
        np.testing.assert_array_equal(
            np.asarray(vmapped), np.asarray([-1.0, 2.0], dtype=np.float32)
        )

        # Additional eager AD transforms reject invalid scalars with tracer-free error messages.
        bad_f32 = jnp.asarray(-1.0, dtype=jnp.float32)

        def _bounded_sq(x: jax.Array) -> jax.Array:
            return (
                validate_scalar_bound(
                    x, name="dt", lower=0.0, inclusive=(False, True), require_finite=True
                )[1]
                ** 2
            )

        for transform_call in (
            lambda: jax.vjp(_bounded_sq, bad_f32),
            lambda: jax.linearize(_bounded_sq, bad_f32),
            lambda: jax.hessian(_bounded_sq)(bad_f32),
            lambda: jax.jacfwd(_bounded_sq)(bad_f32),
            lambda: jax.jacrev(_bounded_sq)(bad_f32),
        ):
            with pytest.raises(ValueError, match="violates the bound under an eager transform"):
                transform_call()

        # Composed abstract transforms (jit(grad), vmap(grad), lax.scan) trace without raising.
        assert float(jax.jit(jax.grad(_bounded_sq))(bad_f32)) == -2.0
        vm_grad = jax.vmap(jax.grad(_bounded_sq))(jnp.asarray([-1.0, 2.0], dtype=jnp.float32))
        np.testing.assert_array_equal(
            np.asarray(vm_grad), np.asarray([-2.0, 4.0], dtype=jnp.float32)
        )
        _, scan_out = jax.lax.scan(
            lambda c, x: (c, _bounded_sq(x)),
            jnp.int32(0),
            jnp.asarray([-1.0, 2.0], dtype=jnp.float32),
        )
        np.testing.assert_array_equal(
            np.asarray(scan_out), np.asarray([1.0, 4.0], dtype=jnp.float32)
        )

    def test_calibrax_validators_reject_invalid_scalars_under_eager_grad(self) -> None:
        """Calibrax metric and statistics validators reject out-of-range eager AD tracers."""
        pts = jnp.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32)
        cost = jnp.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float32)
        scores = jnp.asarray([0.9, 0.2, 0.7, 0.1], dtype=jnp.float32)
        rel = jnp.asarray([1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
        times = jnp.asarray([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
        events = jnp.asarray([1, 1, 0, 1], dtype=jnp.int32)
        decoys = jnp.asarray([False, True, False, True])
        pvals = jnp.asarray([0.01, 0.2, 0.5], dtype=jnp.float32)

        with pytest.raises(ValueError, match="regularization"):
            jax.grad(lambda r: sinkhorn_divergence(pts, pts, regularization=r))(
                jnp.asarray(-0.1, dtype=jnp.float32)
            )
        with pytest.raises(ValueError, match="epsilon"):
            jax.grad(lambda e: jnp.sum(unbalanced_sinkhorn_plan(cost, epsilon=e, rho=1.0)))(
                jnp.asarray(-0.1, dtype=jnp.float32)
            )
        with pytest.raises(ValueError, match="alpha"):
            jax.grad(lambda a: bedroc(scores, rel, alpha=a))(jnp.asarray(-1.0, dtype=jnp.float32))
        with pytest.raises(ValueError, match="horizon"):
            jax.grad(lambda h: uno_c_index(scores, times, events, horizon=h))(
                jnp.asarray(-1.0, dtype=jnp.float32)
            )
        with pytest.raises(ValueError, match="pi0"):
            jax.grad(lambda p: jnp.sum(target_decoy_qvalues(scores, decoys, pi0=p)))(
                jnp.asarray(-0.5, dtype=jnp.float32)
            )
        with pytest.raises(ValueError, match="invest_fraction"):
            jax.grad(lambda g: jnp.sum(alpha_investing(pvals, invest_fraction=g).thresholds))(
                jnp.asarray(1.5, dtype=jnp.float32)
            )
