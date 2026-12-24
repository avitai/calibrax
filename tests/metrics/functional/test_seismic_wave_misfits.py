"""Tests for Hilbert-envelope, AWI, and unbalanced-OT seismic misfits."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics import MetricRegistry
from calibrax.metrics.functional.seismic import (
    _pow2_exponent,
    seismic_awi_misfit,
    seismic_envelope_misfit,
    seismic_unbalanced_ot_misfit,
)


def _ricker(t: jax.Array, f0: float, t0: float) -> jax.Array:
    """Zero-phase Ricker wavelet centered at ``t0``."""
    u = jnp.pi * jnp.asarray(f0, dtype=t.dtype) * (t - jnp.asarray(t0, dtype=t.dtype))
    u2 = u * u
    return (jnp.ones((), dtype=t.dtype) - jnp.asarray(2.0, dtype=t.dtype) * u2) * jnp.exp(-u2)


def _awi_forward_np(
    p_np: np.ndarray,
    d_np: np.ndarray,
    *,
    reg: float,
    dt: float,
    normalized: bool,
) -> float:
    """Independent pure-NumPy float64 AWI forward oracle."""
    p2 = np.atleast_2d(np.asarray(p_np, dtype=np.float64))
    d2 = np.atleast_2d(np.asarray(d_np, dtype=np.float64))
    n_time = p2.shape[-1]
    fft_len = 1 << max(2 * n_time - 2, 0).bit_length()
    p_hat = np.fft.rfft(p2, n=fft_len, axis=-1)
    d_hat = np.fft.rfft(d2, n=fft_len, axis=-1)
    p_pow = p_hat.real**2 + p_hat.imag**2
    p_max = np.max(p_pow, axis=-1, keepdims=True)
    v_hat = np.conj(p_hat) * d_hat / (p_pow + reg * p_max)
    v_time = np.fft.irfft(v_hat, n=fft_len, axis=-1)
    idx = np.arange(fft_len)
    tau = np.where(idx <= fft_len // 2, idx, idx - fft_len).astype(np.float64) * dt
    weighted = np.sum((tau[None, :] * v_time) ** 2, axis=-1)
    if not normalized:
        return float(np.mean(0.5 * weighted))
    return float(np.mean(0.5 * weighted / np.sum(v_time**2, axis=-1)))


def _awi_forward_jax_f64(
    p: jax.Array,
    d: jax.Array,
    *,
    reg: float,
    dt: float,
    normalized: bool,
) -> jax.Array:
    """Plain float64 textbook AWI definition used solely for oracle conditioning."""
    p2 = jnp.atleast_2d(p.astype(jnp.float64))
    d2 = jnp.atleast_2d(d.astype(jnp.float64))
    n_time = p2.shape[-1]
    fft_len = 1 << max(2 * n_time - 2, 0).bit_length()
    p_hat = jnp.fft.rfft(p2, n=fft_len, axis=-1)
    d_hat = jnp.fft.rfft(d2, n=fft_len, axis=-1)
    p_pow = jnp.real(p_hat) ** 2 + jnp.imag(p_hat) ** 2
    p_max = jnp.max(p_pow, axis=-1, keepdims=True)
    denom = (p_pow + jnp.float64(reg) * p_max).astype(p_hat.dtype)
    v_hat = jnp.conj(p_hat) * d_hat / denom
    v_time = jnp.fft.irfft(v_hat, n=fft_len, axis=-1)
    idx = jnp.arange(fft_len, dtype=jnp.int32)
    tau = jnp.where(idx <= fft_len // 2, idx, idx - fft_len).astype(jnp.float64) * jnp.float64(dt)
    weighted = jnp.sum((tau[None, :] * v_time) ** 2, axis=-1)
    if not normalized:
        return jnp.mean(jnp.float64(0.5) * weighted)
    return jnp.mean(jnp.float64(0.5) * weighted / jnp.sum(v_time**2, axis=-1))


def _analytical_awi_grad_np(
    p_np: np.ndarray, d_np: np.ndarray, *, reg: float, dt: float
) -> np.ndarray:
    """Independent pure-NumPy analytical Fourier-space Wirtinger gradient for normalized AWI."""
    n_traces, n_time = p_np.shape
    fft_len = 1 << max(2 * n_time - 2, 0).bit_length()
    p_hat = np.fft.rfft(p_np, n=fft_len, axis=-1)
    d_hat = np.fft.rfft(d_np, n=fft_len, axis=-1)
    p_pow = p_hat.real**2 + p_hat.imag**2
    k_star = np.argmax(p_pow, axis=-1)
    p_max = p_pow[np.arange(n_traces), k_star][:, None]
    denom = p_pow + reg * p_max
    v_hat = np.conj(p_hat) * d_hat / denom
    v_time = np.fft.irfft(v_hat, n=fft_len, axis=-1)
    idx = np.arange(fft_len)
    tau = np.where(idx <= fft_len // 2, idx, idx - fft_len).astype(np.float64) * dt
    num = np.sum((tau[None, :] * v_time) ** 2, axis=-1, keepdims=True)
    den = np.sum(v_time**2, axis=-1, keepdims=True)
    v_bar = ((tau[None, :] ** 2 - num / den) * v_time) / (n_traces * den)
    rfft_weights = np.full((fft_len // 2 + 1,), 2.0, dtype=np.float64)
    rfft_weights[0] = 1.0
    rfft_weights[-1] = 1.0
    g_hat = (rfft_weights[None, :] / fft_len) * np.conj(np.fft.rfft(v_bar, n=fft_len, axis=-1))
    re_gv_over_d = np.real(g_hat * v_hat / denom)
    c_hat = np.conj(g_hat * d_hat / denom) - 2.0 * re_gv_over_d * np.conj(p_hat)
    s_mu = -np.sum(re_gv_over_d, axis=-1)
    c_hat[np.arange(n_traces), k_star] += (
        2.0 * reg * s_mu * np.conj(p_hat[np.arange(n_traces), k_star])
    )
    return (
        fft_len
        * np.fft.irfft(np.conj(c_hat) / rfft_weights[None, :], n=fft_len, axis=-1)[:, :n_time]
    )


class TestSeismicEnvelopeAwiAndUnbalancedOT:
    """Verify cycle-skip resistance, analytic identities, AD, and strict dtype safety."""

    def test_envelope_misfit_exact_analytic_envelope_and_zero_trace_ad(self) -> None:
        """Hilbert envelope of a pure cosine equals constant amplitude; zero-trace grad is finite."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            n = 64
            k = jnp.arange(n, dtype=jnp.float64)
            # Exact periodic tone: |z(k)| == amp everywhere.
            c1 = 2.0 * jnp.cos(2.0 * jnp.pi * 5.0 * k / n)
            c2 = 3.5 * jnp.cos(2.0 * jnp.pi * 5.0 * k / n + 0.7)
            val = seismic_envelope_misfit(c1, c2, power=1.0)
            assert_forward_error(
                val,
                jnp.asarray((2.0 - 3.5) ** 2, dtype=jnp.float64),
                condition=20.0,
                what="cosine amplitude envelope misfit",
            )
            val_sq = seismic_envelope_misfit(c1, c2, power=2.0)
            assert_forward_error(
                val_sq,
                jnp.asarray((4.0 - 12.25) ** 2, dtype=jnp.float64),
                condition=20.0,
                what="cosine energy envelope misfit",
            )
            assert float(seismic_envelope_misfit(c1, c1)) == 0.0

            # Zero trace must produce finite zero gradient (safe_sqrt guard).
            zeros = jnp.zeros((2, n), dtype=jnp.float64)
            g_zero = jax.grad(lambda p: seismic_envelope_misfit(p, zeros))(zeros)
            assert float(jnp.max(jnp.abs(g_zero))) == 0.0

    def test_awi_misfit_exact_quadratic_shift_convexity_and_ad(self) -> None:
        """AWI matching filter on shifted deltas yields exact 0.5 * shift^2 and convex shift basin."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            dt = 0.02
            n = 64
            # Impulse at index 10 vs shifted impulse at index 16 -> exact lag = 6 * dt.
            p_imp = jnp.zeros((n,), dtype=jnp.float64).at[10].set(1.0)
            d_imp = jnp.zeros((n,), dtype=jnp.float64).at[16].set(1.0)
            awi_imp = seismic_awi_misfit(p_imp, d_imp, reg=1e-4, dt=dt, normalized=True)
            assert_forward_error(
                awi_imp,
                jnp.asarray(0.5 * (6.0 * dt) ** 2, dtype=jnp.float64),
                condition=50.0,
                what="AWI exact impulse time-shift misfit",
            )
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            assert (
                abs(float(seismic_awi_misfit(p_imp, p_imp, reg=1e-4, dt=dt)))
                <= 30.0 * (dt**2) * u_64
            )

            # Cycle-skipped Ricker wavelets: AWI grows monotonically with time shift.
            t = jnp.arange(128, dtype=jnp.float64) * 0.01
            obs = _ricker(t, 12.0, 0.5)
            misfits = [
                float(seismic_awi_misfit(_ricker(t, 12.0, 0.5 + s), obs, reg=1e-2, dt=0.01))
                for s in (0.0, 0.05, 0.12, 0.20)
            ]
            assert misfits[0] < misfits[1] < misfits[2] < misfits[3]

            # Exact reverse-mode grad matches jacfwd and an independent pure-NumPy
            # analytical Fourier-space Wirtinger adjoint across all 256 entries.
            pred = jnp.stack([_ricker(t, 12.0, 0.58), _ricker(t, 12.0, 0.44)])
            targ = jnp.stack([obs, obs])
            reg = 1e-2
            dt_ricker = 0.01

            def awi_fn(p: jax.Array) -> jax.Array:
                return seismic_awi_misfit(p, targ, reg=reg, dt=dt_ricker)

            g_awi = jax.grad(awi_fn)(pred)
            jf_awi = jax.jacfwd(awi_fn)(pred)
            assert_forward_error(g_awi, jf_awi, condition=50.0, what="AWI grad vs jacfwd")

            grad_ref_arr = jnp.asarray(
                _analytical_awi_grad_np(
                    np.asarray(pred, dtype=np.float64),
                    np.asarray(targ, dtype=np.float64),
                    reg=reg,
                    dt=dt_ricker,
                ),
                dtype=jnp.float64,
            )

            def awi_ref_f64(p: jax.Array) -> jax.Array:
                return _awi_forward_jax_f64(p, targ, reg=reg, dt=dt_ricker, normalized=True)

            cond = mixed_condition_number(jax.grad(awi_ref_f64), pred)
            assert_forward_error(
                g_awi,
                grad_ref_arr,
                condition=cond,
                what="AWI grad vs analytical Wirtinger adjoint",
            )

    @pytest.mark.parametrize("scale", [1e-20, 1e20])
    def test_awi_misfit_extreme_scale_invariance_float32_and_grad(self, scale: float) -> None:
        """AWI survives 1e-20 and 1e20 float32 traces and extreme d/p ratios against float64."""
        with jax.enable_x64(True):
            t64 = jnp.arange(64, dtype=jnp.float64) * jnp.float64(0.01)
            p64 = _ricker(t64, 10.0, 0.36)
            d64 = _ricker(t64, 10.0, 0.28)
            p_np = np.asarray(p64, dtype=np.float64)
            d_np = np.asarray(d64, dtype=np.float64)
            ref_norm_f64 = jnp.float64(
                _awi_forward_np(p_np, d_np, reg=1e-2, dt=0.01, normalized=True)
            )
            ref_unnorm_f64 = jnp.float64(
                _awi_forward_np(p_np, d_np, reg=1e-2, dt=0.01, normalized=False)
            )
            cond_norm = mixed_condition_number(
                lambda a, b: _awi_forward_jax_f64(a, b, reg=1e-2, dt=0.01, normalized=True),
                p64,
                d64,
            )
            cond_unnorm = mixed_condition_number(
                lambda a, b: _awi_forward_jax_f64(a, b, reg=1e-2, dt=0.01, normalized=False),
                p64,
                d64,
            )
            grad_ref_f64 = jnp.asarray(
                _analytical_awi_grad_np(p_np[None, :], d_np[None, :], reg=1e-2, dt=0.01)[0],
                dtype=jnp.float64,
            )
            cond_grad = mixed_condition_number(
                jax.grad(
                    lambda a: _awi_forward_jax_f64(a, d64, reg=1e-2, dt=0.01, normalized=True)
                ),
                p64,
            )

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
            p_base = p64.astype(jnp.float32)
            d_base = d64.astype(jnp.float32)
            s = jnp.float32(scale)
            got_norm = seismic_awi_misfit(
                p_base * s, d_base * s, reg=1e-2, dt=0.01, normalized=True
            )
            assert_forward_error(
                got_norm, ref_norm_f64, condition=cond_norm, what=f"normalized AWI at scale={scale}"
            )
            got_unnorm = seismic_awi_misfit(
                p_base * s, d_base * s, reg=1e-2, dt=0.01, normalized=False
            )
            assert_forward_error(
                got_unnorm,
                ref_unnorm_f64,
                condition=cond_unnorm,
                what=f"unnormalized AWI at scale={scale}",
            )
            # Cross-scale normalized AWI (40 orders of magnitude between pred and target).
            got_cross = seismic_awi_misfit(
                p_base * s, d_base / s, reg=1e-2, dt=0.01, normalized=True
            )
            assert_forward_error(
                got_cross,
                ref_norm_f64,
                condition=cond_norm,
                what=f"cross-scale AWI at scale={scale}",
            )
            # Reverse-mode gradient scales as 1 / s for degree-0 normalized AWI.
            g_scaled = jax.grad(
                lambda x: seismic_awi_misfit(x, d_base * s, reg=1e-2, dt=0.01, normalized=True)
            )(p_base * s)
            assert jnp.all(jnp.isfinite(g_scaled))
            assert_forward_error(
                g_scaled * s, grad_ref_f64, condition=cond_grad, what=f"AWI grad at scale={scale}"
            )

    @pytest.mark.parametrize(
        ("p_scale", "d_scale", "dt"),
        [
            (1.0, 1.0, 1.0),
            (1.0, 1e15, 1e-2),
            (1.0, 3e19, 4e-3),
            (1.0, 1e20, 1e-3),
            (1.0, 1e-20, 1e3),
            (1e20, 1e20, 1.0),
            (1e-20, 1e-20, 1.0),
        ],
    )
    def test_awi_unnormalized_asymmetric_amplitude_ratios_against_float64(
        self, p_scale: float, d_scale: float, dt: float
    ) -> None:
        """Unnormalized AWI values and both gradients match float64 oracle across 1e+-20 grid."""
        reg = 1e-2
        with jax.enable_x64(True):
            t64 = jnp.arange(50, dtype=jnp.float64) * jnp.float64(0.02)
            p_base = jnp.stack([_ricker(t64, 6.0, 0.48), _ricker(t64, 6.0, 0.53)])
            d_base = jnp.stack([_ricker(t64, 6.0, 0.42), _ricker(t64, 6.0, 0.46)])
            p64 = p_base * jnp.float64(p_scale)
            d64 = d_base * jnp.float64(d_scale)

            def ref_fn(a: jax.Array, b: jax.Array) -> jax.Array:
                return _awi_forward_jax_f64(a, b, reg=reg, dt=dt, normalized=False)

            ref_val = ref_fn(p64, d64)
            ref_gp = jax.grad(lambda a: ref_fn(a, d64))(p64)
            ref_gd = jax.grad(lambda b: ref_fn(p64, b))(d64)
            cond_val = mixed_condition_number(ref_fn, p64, d64)
            cond_gp = mixed_condition_number(jax.grad(lambda a: ref_fn(a, d64)), p64)
            cond_gd = mixed_condition_number(jax.grad(lambda b: ref_fn(p64, b)), d64)

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
            p32 = p64.astype(jnp.float32)
            d32 = d64.astype(jnp.float32)

            def fn(a: jax.Array, b: jax.Array) -> jax.Array:
                return seismic_awi_misfit(a, b, reg=reg, dt=dt, normalized=False)

            got_val = fn(p32, d32)
            got_gp = jax.grad(lambda a: fn(a, d32))(p32)
            got_gd = jax.grad(lambda b: fn(p32, b))(d32)
            assert_forward_error(
                got_val,
                ref_val,
                condition=cond_val,
                what=f"unnormalized AWI val p={p_scale} d={d_scale} dt={dt}",
            )
            assert_forward_error(
                got_gp,
                ref_gp,
                condition=cond_gp,
                what=f"unnormalized AWI grad_p p={p_scale} d={d_scale} dt={dt}",
            )
            assert_forward_error(
                got_gd,
                ref_gd,
                condition=cond_gd,
                what=f"unnormalized AWI grad_d p={p_scale} d={d_scale} dt={dt}",
            )

    def test_awi_unnormalized_near_match_hvp_transforms_and_zero_traces(self) -> None:
        """Verify near-matching target grad, float64 HVP, jit/vmap/jvp, and zero-trace grads."""
        reg = 1e-2
        with jax.enable_x64(True):
            t64 = jnp.arange(50, dtype=jnp.float64) * jnp.float64(0.02)
            p_base = jnp.stack([_ricker(t64, 6.0, 0.48), _ricker(t64, 6.0, 0.53)])
            # Near-matching target at ratio 1e-18 (grad w.r.t. target stays float32-normal).
            d_near64 = (
                p_base + jnp.float64(1e-3) * _ricker(t64, 6.0, 0.46)[None, :]
            ) * jnp.float64(1e-18)

            def ref_near(a: jax.Array, b: jax.Array) -> jax.Array:
                return _awi_forward_jax_f64(a, b, reg=reg, dt=1.0, normalized=False)

            ref_gd_near = jax.grad(lambda b: ref_near(p_base, b))(d_near64)
            cond_gd_near = mixed_condition_number(jax.grad(lambda b: ref_near(p_base, b)), d_near64)

            # Float64 Hessian-vector product at ratio=1e-20, dt=1e3 matches reference.
            d_ext64 = jnp.stack([_ricker(t64, 6.0, 0.42), _ricker(t64, 6.0, 0.46)]) * jnp.float64(
                1e-20
            )
            v_dir64 = jnp.stack([_ricker(t64, 6.0, 0.55), _ricker(t64, 6.0, 0.44)])

            def ref_ext(a: jax.Array) -> jax.Array:
                return _awi_forward_jax_f64(a, d_ext64, reg=reg, dt=1e3, normalized=False)

            def impl_ext(a: jax.Array) -> jax.Array:
                return seismic_awi_misfit(a, d_ext64, reg=reg, dt=1e3, normalized=False)

            with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
                hvp_ref = jax.jvp(jax.grad(ref_ext), (p_base,), (v_dir64,))[1]
                hvp_got = jax.jvp(jax.grad(impl_ext), (p_base,), (v_dir64,))[1]
                cond_hvp = mixed_condition_number(
                    lambda a: jax.jvp(jax.grad(ref_ext), (a,), (v_dir64,))[1], p_base
                )
                assert_forward_error(
                    hvp_got, hvp_ref, condition=cond_hvp, what="unnormalized AWI float64 HVP"
                )

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
            p32 = p_base.astype(jnp.float32)
            d_near32 = d_near64.astype(jnp.float32)
            got_gd_near = jax.grad(
                lambda b: seismic_awi_misfit(p32, b, reg=reg, dt=1.0, normalized=False)
            )(d_near32)
            assert_forward_error(
                got_gd_near,
                ref_gd_near,
                condition=cond_gd_near,
                what="unnormalized AWI near-match grad_d at 1e-18",
            )

            # jit, vmap, jvp, and grad parity on unscaled input.
            t32 = t64.astype(jnp.float32)
            d32 = jnp.stack([_ricker(t32, 6.0, 0.42), _ricker(t32, 6.0, 0.46)])
            v32 = v_dir64.astype(jnp.float32)
            fn_un = lambda a, b: seismic_awi_misfit(a, b, reg=reg, dt=1e-2, normalized=False)  # noqa: E731
            val_eager = fn_un(p32, d32)
            val_jit = jax.jit(fn_un)(p32, d32)
            assert_forward_error(val_jit, val_eager, condition=2.0, what="AWI unnorm jit")
            per_vmapped = jax.vmap(fn_un)(p32, d32)
            assert_forward_error(
                jnp.mean(per_vmapped), val_eager, condition=2.0, what="AWI unnorm vmap"
            )
            _, djvp = jax.jvp(lambda a: fn_un(a, d32), (p32,), (v32,))
            g_p = jax.grad(lambda a: fn_un(a, d32))(p32)
            assert_forward_error(
                djvp, jnp.sum(g_p * v32), condition=5.0, what="AWI unnorm jvp vs grad"
            )

            # Zero prediction trace, zero target trace, and all-zero target have finite gradients.
            zeros = jnp.zeros_like(p32)
            for pa, da in (
                (zeros, d32),
                (p32, zeros),
                (p32.at[1].set(jnp.float32(0.0)), d32),
                (p32, d32.at[1].set(jnp.float32(0.0))),
            ):
                gp, gd = jax.grad(fn_un, argnums=(0, 1))(pa, da)
                assert jnp.all(jnp.isfinite(gp))
                assert jnp.all(jnp.isfinite(gd))

    def test_pow2_exponent_matches_numpy_frexp_on_normal_and_subnormal_powers(self) -> None:
        """_pow2_exponent matches np.frexp(x)[1] - 1 on normal and subnormal powers of two."""
        f32_vals = np.array(
            [
                np.ldexp(np.float32(1.0), -149),
                np.ldexp(np.float32(8.0), -149),
                np.ldexp(np.float32(1.0), -127),
                np.ldexp(np.float32(1.0), -126),
                np.float32(1.0),
                np.ldexp(np.float32(1.0), 127),
            ],
            dtype=np.float32,
        )
        f32_expected = (np.frexp(f32_vals)[1] - 1).astype(np.int32)
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
            x32 = jnp.asarray(f32_vals)
            np.testing.assert_array_equal(np.asarray(_pow2_exponent(x32)), f32_expected)
            np.testing.assert_array_equal(np.asarray(jax.jit(_pow2_exponent)(x32)), f32_expected)
            np.testing.assert_array_equal(np.asarray(jax.vmap(_pow2_exponent)(x32)), f32_expected)

        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            f64_vals = np.array(
                [
                    np.ldexp(np.float64(1.0), -1074),
                    np.ldexp(np.float64(8.0), -1074),
                    np.ldexp(np.float64(1.0), -1023),
                    np.ldexp(np.float64(1.0), -1022),
                    np.float64(1.0),
                    np.ldexp(np.float64(1.0), 1023),
                ],
                dtype=np.float64,
            )
            f64_expected = (np.frexp(f64_vals)[1] - 1).astype(np.int32)
            x64 = jnp.asarray(f64_vals)
            np.testing.assert_array_equal(np.asarray(_pow2_exponent(x64)), f64_expected)
            np.testing.assert_array_equal(np.asarray(jax.jit(_pow2_exponent)(x64)), f64_expected)
            np.testing.assert_array_equal(np.asarray(jax.vmap(_pow2_exponent)(x64)), f64_expected)

    def test_unbalanced_ot_misfit_zero_identity_shift_monotonicity_and_ad(self) -> None:
        """Unbalanced OT seismic misfit is 0 at p==t, monotone in shift, and differentiable."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            t = jnp.arange(32, dtype=jnp.float64) * 0.05
            obs = _ricker(t, 4.0, 0.6)
            same = seismic_unbalanced_ot_misfit(
                obs, obs, epsilon=0.05, rho=1.0, dt=0.05, max_iterations=400, tol=1e-11
            )
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            assert abs(float(same)) <= 30.0 * float(jnp.sum(jnp.abs(obs)) + 1.0) * u_64

            # Amplitude mismatch + shift: stays strictly positive and grows with shift.
            m_small = float(
                seismic_unbalanced_ot_misfit(
                    _ricker(t, 4.0, 0.68), obs, epsilon=0.05, rho=1.0, dt=0.05, tol=1e-10
                )
            )
            m_large = float(
                seismic_unbalanced_ot_misfit(
                    _ricker(t, 4.0, 0.90), obs, epsilon=0.05, rho=1.0, dt=0.05, tol=1e-10
                )
            )
            assert 0.0 < m_small < m_large

            # Reverse-mode grad matches jacfwd and an independent unrolled fixed-point oracle
            # (differentiating directly through log-domain Sinkhorn iterations without envelope
            # stop_gradient, eliminating finite-difference truncation/stopping noise).
            t_ad = jnp.arange(16, dtype=jnp.float64) * 0.1
            obs_ad = _ricker(t_ad, 3.0, 0.6)
            pred_ad = _ricker(t_ad, 3.0, 0.75)

            def uot_fn(p: jax.Array) -> jax.Array:
                return seismic_unbalanced_ot_misfit(
                    p, obs_ad, epsilon=0.1, rho=0.8, dt=0.1, max_iterations=1000, tol=1e-14
                )

            g = jax.grad(uot_fn)(pred_ad)
            jf = jax.jacfwd(uot_fn)(pred_ad)

            cost_ad = jnp.asarray(0.5, dtype=jnp.float64) * (t_ad[:, None] - t_ad[None, :]) ** 2
            eps_v = jnp.asarray(0.1, dtype=jnp.float64)
            rho_v = jnp.asarray(0.8, dtype=jnp.float64)
            tau_v = rho_v / (rho_v + eps_v)

            def _unrolled_uot_core(mu_in: jax.Array, nu_in: jax.Array) -> jax.Array:
                la, lb = jnp.log(mu_in), jnp.log(nu_in)

                def _step(
                    carry: tuple[jax.Array, jax.Array], _: None
                ) -> tuple[tuple[jax.Array, jax.Array], None]:
                    _f_c, g_c = carry
                    f_n = (
                        -tau_v
                        * eps_v
                        * jax.nn.logsumexp(lb[None, :] + (g_c[None, :] - cost_ad) / eps_v, axis=1)
                    )
                    g_n = (
                        -tau_v
                        * eps_v
                        * jax.nn.logsumexp(la[:, None] + (f_n[:, None] - cost_ad) / eps_v, axis=0)
                    )
                    return (f_n, g_n), None

                (f_u, g_u), _ = jax.lax.scan(
                    _step, (jnp.zeros_like(mu_in), jnp.zeros_like(nu_in)), None, length=400
                )
                return (
                    -rho_v * jnp.sum(mu_in * jnp.exp(-f_u / rho_v))
                    - rho_v * jnp.sum(nu_in * jnp.exp(-g_u / rho_v))
                    - eps_v
                    * jnp.sum(
                        mu_in[:, None]
                        * nu_in[None, :]
                        * jnp.exp((f_u[:, None] + g_u[None, :] - cost_ad) / eps_v)
                    )
                )

            def _unrolled_seismic_uot(p: jax.Array) -> jax.Array:
                pp, tp = jax.nn.softplus(p), jax.nn.softplus(obs_ad)
                pn, tn = jax.nn.softplus(-p), jax.nn.softplus(-obs_ad)
                half = jnp.asarray(0.5, dtype=jnp.float64)
                d_pos = _unrolled_uot_core(pp, tp) - half * (
                    _unrolled_uot_core(pp, pp) + _unrolled_uot_core(tp, tp)
                )
                d_neg = _unrolled_uot_core(pn, tn) - half * (
                    _unrolled_uot_core(pn, pn) + _unrolled_uot_core(tn, tn)
                )
                return d_pos + d_neg

            g_unrolled = jax.grad(_unrolled_seismic_uot)(pred_ad)
            grad_cancel_cond = float(
                jnp.sum(jax.nn.softplus(pred_ad)) / jnp.linalg.norm(g_unrolled)
            )
            assert_forward_error(
                g, jf, condition=grad_cancel_cond, what="UOT seismic grad vs jacfwd"
            )
            assert_forward_error(
                g,
                g_unrolled,
                condition=grad_cancel_cond,
                what="UOT seismic envelope grad vs unrolled fixed-point",
            )

    def test_nan_inf_propagation_odd_hilbert_and_option_variants(self) -> None:
        """NaN/Inf propagate cleanly; odd Hilbert, AWI normalized=False, and UOT modes work."""
        with jax.enable_x64(True):
            valid = jnp.sin(jnp.linspace(0.0, 2.0 * jnp.pi, 17, dtype=jnp.float64))
            nan_tr = valid.at[3].set(jnp.nan)
            inf_tr = valid.at[3].set(jnp.inf)

            # Envelope odd-length Hilbert + power=1.5 NaN propagation (not swallowed as 0).
            assert float(seismic_envelope_misfit(valid, valid, power=1.5)) == 0.0
            assert bool(jnp.isnan(seismic_envelope_misfit(nan_tr, nan_tr, power=1.5)))
            assert bool(jnp.isnan(seismic_envelope_misfit(nan_tr, valid, power=1.5)))

            # AWI normalized=False and NaN/Inf propagation in either argument.
            assert float(seismic_awi_misfit(valid, jnp.roll(valid, 2), normalized=False)) > 0.0
            assert bool(jnp.isnan(seismic_awi_misfit(nan_tr, valid)))
            assert bool(jnp.isnan(seismic_awi_misfit(valid, nan_tr)))
            assert bool(jnp.isnan(seismic_awi_misfit(inf_tr, valid)))

            # UOT "softplus" and "nonnegative" normalization modes.
            pos_a = jnp.abs(valid[:12]) + 0.1
            pos_b = jnp.roll(pos_a, 2)
            assert (
                float(
                    seismic_unbalanced_ot_misfit(
                        valid[:12], jnp.roll(valid[:12], 2), normalization="softplus", dt=0.1
                    )
                )
                > 0.0
            )
            assert (
                float(
                    seismic_unbalanced_ot_misfit(pos_a, pos_b, normalization="nonnegative", dt=0.1)
                )
                > 0.0
            )

    def test_registrations_and_validation_errors(self) -> None:
        """All 3 new seismic misfits are registered and reject invalid hyperparameters."""
        registry = MetricRegistry()
        for name in (
            "seismic_envelope_misfit",
            "seismic_awi_misfit",
            "seismic_unbalanced_ot_misfit",
        ):
            assert registry.has(name)
        tr = jnp.ones((16,), dtype=jnp.float32)
        with pytest.raises(ValueError, match="power"):
            seismic_envelope_misfit(tr, tr, power=0.0)
        with pytest.raises(ValueError, match="reg"):
            seismic_awi_misfit(tr, tr, reg=-1.0)
        with pytest.raises(ValueError, match="dt"):
            seismic_awi_misfit(tr, tr, dt=0.0)
        with pytest.raises(ValueError, match="normalization"):
            seismic_unbalanced_ot_misfit(tr, tr, normalization="unknown")

    def test_awi_unnormalized_inactive_trace_does_not_overflow_scale_ratio(self) -> None:
        """Inactive zero-prediction trace paired with 1e20 target stays finite under debug_infs."""
        t = jnp.linspace(0.0, 1.0, 64, dtype=jnp.float32)
        active_p = _ricker(t, t0=0.45, f0=12.0)
        active_d = _ricker(t, t0=0.50, f0=12.0)
        pred = jnp.stack([active_p, jnp.zeros_like(active_p)])
        target = jnp.stack([active_d, active_d * jnp.float32(1e20)])

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
            val, grad = jax.value_and_grad(
                lambda p: seismic_awi_misfit(p, target, dt=1.0 / 63.0, normalized=False)
            )(pred)

        assert jnp.isfinite(val)
        assert jnp.all(jnp.isfinite(grad))
        assert float(jnp.max(jnp.abs(grad[1]))) == 0.0
