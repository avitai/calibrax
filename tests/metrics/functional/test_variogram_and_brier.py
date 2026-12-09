"""Tests for weighted/masked ``brier_score`` and multivariate ``variogram_score``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics import MetricRegistry
from calibrax.metrics.functional import brier_score, variogram_score


def _naive_variogram_float64(
    pred: np.ndarray,
    target: np.ndarray,
    *,
    order: float = 0.5,
    fair: bool = False,
    feature_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Reference O(N M^2 D^2) Scheuerer & Hamill (2015) / scoringrules variogram score."""
    _, n_members, n_outputs = pred.shape
    w = (
        np.ones((n_outputs, n_outputs), dtype=np.float64)
        if feature_weights is None
        else feature_weights
    )
    pred_diff = np.abs(pred[:, :, :, None] - pred[:, :, None, :]) ** order
    obs_diff = np.abs(target[:, :, None] - target[:, None, :]) ** order
    if not fair:
        mean_diff = np.mean(pred_diff, axis=1)
        return np.sum(w[None, :, :] * (obs_diff - mean_diff) ** 2, axis=(-2, -1))
    # Explicit O(N M^2 D^2) E_1 - 0.5 * E_2 formula from scoringrules.core.variogram._score.
    e1 = np.mean(
        np.sum(w[None, None, :, :] * (pred_diff - obs_diff[:, None, :, :]) ** 2, axis=(-2, -1)),
        axis=1,
    )
    spread = pred_diff[:, :, None, :, :] - pred_diff[:, None, :, :, :]
    e2 = np.sum(
        np.sum(w[None, None, None, :, :] * (spread**2), axis=(-2, -1)),
        axis=(-2, -1),
    ) / float(n_members * (n_members - 1))
    return e1 - 0.5 * e2


class TestWeightedBrierScore:
    """Weighted, masked, axis-reduced, and float64-accurate ``brier_score``."""

    def test_weighted_masked_and_axis_reductions_match_float64_reference(self) -> None:
        rng = np.random.default_rng(11)
        p_np = rng.uniform(0.05, 0.95, size=(6, 4))
        t_np = rng.integers(0, 2, size=(6, 4)).astype(np.float64)
        mask_np = rng.random(size=(6, 4)) > 0.25
        weights_np = rng.uniform(0.2, 3.0, size=(6, 4))

        p32 = jnp.asarray(p_np, dtype=jnp.float32)
        t32 = jnp.asarray(t_np, dtype=jnp.float32)
        mask = jnp.asarray(mask_np)
        w32 = jnp.asarray(weights_np, dtype=jnp.float32)

        with jax.enable_x64(True):
            p64 = jnp.asarray(p_np, dtype=jnp.float64)
            t64 = jnp.asarray(t_np, dtype=jnp.float64)
            w64 = jnp.asarray(weights_np, dtype=jnp.float64)
            k_wm = mixed_condition_number(
                lambda p, t, w: brier_score(p, t, mask=mask, weights=w), p64, t64, w64
            )
            ref_wm = brier_score(p64, t64, mask=mask, weights=w64)
            ref_axis = brier_score(p64, t64, mask=mask, weights=w64, axis=1)
            ref_none = brier_score(p64, t64, mask=mask, reduction="none")
            assert ref_wm.dtype == jnp.float64

        got_wm = brier_score(p32, t32, mask=mask, weights=w32)
        assert_forward_error(
            got_wm, np.asarray(ref_wm), condition=k_wm, what="weighted brier_score"
        )
        got_axis = brier_score(p32, t32, mask=mask, weights=w32, axis=1)
        assert got_axis.shape == (6,)
        assert_forward_error(
            got_axis, np.asarray(ref_axis), condition=k_wm, what="axis=1 weighted brier_score"
        )
        got_none = brier_score(p32, t32, mask=mask, reduction="none")
        assert got_none.shape == (6, 4)
        np.testing.assert_array_equal(np.asarray(got_none)[~mask_np], 0.0)
        assert_forward_error(
            got_none, np.asarray(ref_none), condition=k_wm, what="unreduced masked brier_score"
        )

    def test_nan_mask_and_zero_weight_gradients_stay_finite_and_exact(self) -> None:
        p = jnp.array([0.2, 0.7, 0.4, 0.9], dtype=jnp.float32)
        t_bad = jnp.array([0.0, jnp.nan, 1.0, jnp.nan], dtype=jnp.float32)
        mask = jnp.array([True, False, True, True])
        weights = jnp.array([1.0, 2.0, 3.0, 0.0], dtype=jnp.float32)

        val, (gp, gw) = jax.value_and_grad(
            lambda pr, wt: brier_score(pr, t_bad, mask=mask, weights=wt), argnums=(0, 1)
        )(p, weights)
        assert bool(jnp.isfinite(val))
        assert bool(jnp.all(jnp.isfinite(gp)))
        assert bool(jnp.all(jnp.isfinite(gw)))
        assert float(gp[1]) == 0.0
        assert float(gp[3]) == 0.0

        # Zero-weight finite entry preserves exact d/dw_i influence derivative.
        t_fin = jnp.array([0.0, 1.0, 1.0, 0.0], dtype=jnp.float32)
        w_zero = jnp.array([1.0, 1.0, 1.0, 0.0], dtype=jnp.float32)
        gw_fin = jax.grad(lambda wt: brier_score(p, t_fin, weights=wt))(w_zero)
        expected_brier = float(brier_score(p[:3], t_fin[:3]))
        expected_dw3 = ((0.9 - 0.0) ** 2 - expected_brier) / 3.0
        assert float(gw_fin[3]) == pytest.approx(expected_dw3, rel=1e-5)

        # Empty selection returns finite 0.0 matching reduce_values contract.
        assert float(brier_score(p, t_bad, mask=jnp.zeros((4,), dtype=bool))) == 0.0


class TestVariogramScore:
    """Scheuerer & Hamill (2015) multivariate variogram score tests."""

    @pytest.mark.parametrize("order", [0.25, 0.5, 1.0, 2.0])
    @pytest.mark.parametrize("fair", [False, True])
    def test_matches_scoringrules_o_m2_reference_in_f32_and_f64(
        self, order: float, fair: bool
    ) -> None:
        rng = np.random.default_rng(17)
        pred_np = rng.normal(size=(5, 7, 4))
        target_np = rng.normal(size=(5, 4))
        fw_np = np.array(
            [
                [1.0, 0.8, 0.4, 0.2],
                [0.8, 1.0, 0.7, 0.3],
                [0.4, 0.7, 1.0, 0.9],
                [0.2, 0.3, 0.9, 1.0],
            ],
            dtype=np.float64,
        )
        ref_per_sample = _naive_variogram_float64(
            pred_np, target_np, order=order, fair=fair, feature_weights=fw_np
        )
        ref_mean = float(np.mean(ref_per_sample))

        with jax.enable_x64(True):
            p64 = jnp.asarray(pred_np, dtype=jnp.float64)
            t64 = jnp.asarray(target_np, dtype=jnp.float64)
            fw64 = jnp.asarray(fw_np, dtype=jnp.float64)
            got64 = variogram_score(p64, t64, order=order, fair=fair, feature_weights=fw64)
            assert got64.dtype == jnp.float64
            kappa = mixed_condition_number(
                lambda p, t: variogram_score(p, t, order=order, fair=fair, feature_weights=fw64),
                p64,
                t64,
            )
            assert_forward_error(
                got64, ref_mean, condition=kappa, what=f"f64 variogram(order={order}, fair={fair})"
            )

        got32 = variogram_score(
            jnp.asarray(pred_np, dtype=jnp.float32),
            jnp.asarray(target_np, dtype=jnp.float32),
            order=order,
            fair=fair,
            feature_weights=jnp.asarray(fw_np, dtype=jnp.float32),
        )
        assert_forward_error(
            got32, ref_mean, condition=kappa, what=f"f32 variogram(order={order}, fair={fair})"
        )

    def test_penalizes_misspecified_correlation_with_matched_marginals(self) -> None:
        rng = np.random.default_rng(101)
        n_samples, n_members, dim = 128, 32, 3
        cov_true = np.array([[1.0, 0.85, 0.85], [0.85, 1.0, 0.85], [0.85, 0.85, 1.0]])
        chol = np.linalg.cholesky(cov_true)
        targets = rng.normal(size=(n_samples, dim)) @ chol.T
        ens_true = rng.normal(size=(n_samples, n_members, dim)) @ chol.T
        ens_indep = rng.normal(size=(n_samples, n_members, dim))

        vs_true = float(variogram_score(ens_true, targets, fair=True))
        vs_indep = float(variogram_score(ens_indep, targets, fair=True))
        assert vs_true < vs_indep

    @pytest.mark.parametrize("order", [0.25, 0.5, 1.0, 2.0])
    def test_jit_vmap_and_grad_finite_at_zero_differences(self, order: float) -> None:
        # Tied components (x_i == x_j) and identical ensemble members exercise 0**order.
        pred = jnp.ones((3, 4, 3), dtype=jnp.float32) * 2.0
        target = jnp.ones((3, 3), dtype=jnp.float32) * 2.0

        val, grad = jax.jit(
            jax.value_and_grad(lambda p: variogram_score(p, target, order=order, fair=True))
        )(pred)
        assert float(val) == 0.0
        assert bool(jnp.all(jnp.isfinite(grad)))

        # vmap across a batch of independent evaluation sets.
        batched_pred = jnp.stack([pred, pred + 1.0], axis=0)
        batched_target = jnp.stack([target, target + 0.5], axis=0)
        vmapped = jax.vmap(lambda p, t: variogram_score(p, t, order=order))(
            batched_pred, batched_target
        )
        assert vmapped.shape == (2,)
        assert bool(jnp.all(jnp.isfinite(vmapped)))

    def test_weighted_masked_nan_safety_and_extreme_scales(self) -> None:
        rng = np.random.default_rng(7)
        pred_np = rng.normal(size=(6, 5, 3))
        target_np = rng.normal(size=(6, 3))
        mask = jnp.array([True, False, True, True, True, True])
        weights = jnp.array([1.0, 2.0, 0.5, 1.5, 0.0, 3.0], dtype=jnp.float32)

        t_bad = (
            jnp.asarray(target_np, dtype=jnp.float32).at[1, 0].set(jnp.nan).at[4, 2].set(jnp.nan)
        )
        val, (gp, gw) = jax.value_and_grad(
            lambda p, w: variogram_score(p, t_bad, mask=mask, weights=w), argnums=(0, 1)
        )(jnp.asarray(pred_np, dtype=jnp.float32), weights)
        assert bool(jnp.isfinite(val))
        assert bool(jnp.all(jnp.isfinite(gp)))
        assert bool(jnp.all(jnp.isfinite(gw)))

        # Extreme magnitudes rescale via pow2_divisor without overflow or underflow,
        # including orders != 0.5 where divisor**(2*order) alone would overflow.
        for scale in (5e17, 5e-18):
            p_sc = jnp.asarray(pred_np * scale, dtype=jnp.float32)
            t_sc = jnp.asarray(target_np * scale, dtype=jnp.float32)
            v_sc, g_sc = jax.value_and_grad(variogram_score)(p_sc, t_sc)
            assert bool(jnp.isfinite(v_sc))
            assert bool(jnp.all(jnp.isfinite(g_sc)))

        # Regression cases where divisor**(2*order) or reverse-mode divisor**(2*order - 1)
        # overflows while the true score and gradient are representable.
        rng_ext = np.random.default_rng(0)
        base_p = 4.0 + 0.05 * rng_ext.standard_normal((1, 6, 4))
        base_t = 4.0 + 0.05 * rng_ext.standard_normal((1, 4))
        for mag_exp, order in ((66, 1.0), (88, 0.75), (43, 1.5), (18, 4.0)):
            mag32 = np.float32(2.0**mag_exp)
            p32 = jnp.asarray((base_p * mag32).astype(np.float32))
            t32 = jnp.asarray((base_t * mag32).astype(np.float32))
            got32, grad32 = jax.value_and_grad(
                lambda p, t=t32, o=order: variogram_score(p, t, order=o)
            )(p32)
            assert bool(jnp.isfinite(got32))
            assert bool(jnp.all(jnp.isfinite(grad32)))
            ref = float(
                np.mean(
                    _naive_variogram_float64(
                        np.asarray(p32, dtype=np.float64),
                        np.asarray(t32, dtype=np.float64),
                        order=order,
                    )
                )
            )
            assert_forward_error(
                got32, ref, condition=25.0, what=f"extreme float32 variogram(order={order})"
            )

        with jax.enable_x64(True):
            mag64 = 2.0**514
            p64 = jnp.asarray(base_p * mag64, dtype=jnp.float64)
            t64 = jnp.asarray(base_t * mag64, dtype=jnp.float64)
            got64 = variogram_score(p64, t64, order=1.0)
            assert bool(jnp.isfinite(got64))
            ref_unit = float(np.mean(_naive_variogram_float64(base_p, base_t, order=1.0)))
            ref_scaled = mag64 * (mag64 * ref_unit)
            assert_forward_error(
                got64, ref_scaled, condition=25.0, what="extreme float64 variogram(order=1.0)"
            )

        # Registry entry exists and is marked proper + differentiable.
        entry = MetricRegistry().get("variogram_score")
        assert entry.properties.is_proper is True
        assert entry.properties.is_differentiable is True

    def test_streaming_memory_nan_propagation_and_jacfwd_jacrev_agreement(self) -> None:
        rng = np.random.default_rng(13)
        pred_np = rng.normal(size=(4, 5, 3))
        target_np = rng.normal(size=(4, 3))

        # Unmasked NaN must propagate NaN in both primal and gradient (never zeroed by guard).
        p_nan = jnp.asarray(pred_np, dtype=jnp.float32).at[0, 0, 0].set(jnp.nan)
        v_nan, g_nan = jax.value_and_grad(lambda p: variogram_score(p, target_np, order=0.5))(p_nan)
        assert bool(jnp.isnan(v_nan))
        assert bool(jnp.any(jnp.isnan(g_nan)))

        # Streaming O(N D^2) reverse-mode memory stays independent of M (<< 67 MiB vectorized).
        p_mem = jnp.ones((256, 50, 32), dtype=jnp.float32)
        t_mem = jnp.ones((256, 32), dtype=jnp.float32)
        mem_vg = (
            jax.jit(jax.value_and_grad(lambda p, t: variogram_score(p, t, order=0.5, fair=True)))
            .lower(p_mem, t_mem)
            .compile()
            .memory_analysis()
        )
        assert mem_vg is not None
        assert mem_vg.temp_size_in_bytes < 16 * 1024 * 1024

        # Forward-mode (jacfwd) and reverse-mode (jacrev) match across all three arguments.
        fw_asym = jnp.array([[1.0, 0.3, 0.7], [0.9, 1.0, 0.4], [0.2, 0.8, 1.0]], dtype=jnp.float32)
        p_small = jnp.asarray(pred_np[:2, :4], dtype=jnp.float32)
        t_small = jnp.asarray(target_np[:2], dtype=jnp.float32)
        jf = jax.jacfwd(
            lambda p, t, w: variogram_score(p, t, order=0.75, fair=True, feature_weights=w),
            argnums=(0, 1, 2),
        )(p_small, t_small, fw_asym)
        jr = jax.jacrev(
            lambda p, t, w: variogram_score(p, t, order=0.75, fair=True, feature_weights=w),
            argnums=(0, 1, 2),
        )(p_small, t_small, fw_asym)
        for g_fwd, g_rev in zip(jf, jr, strict=True):
            assert_forward_error(
                g_fwd, np.asarray(g_rev, dtype=np.float64), condition=10.0, what="jacfwd vs jacrev"
            )

    def test_validation_errors(self) -> None:
        pred = jnp.ones((4, 3, 2), dtype=jnp.float32)
        target = jnp.ones((4, 2), dtype=jnp.float32)
        with pytest.raises(ValueError, match="order must be"):
            variogram_score(pred, target, order=0.0)
        with pytest.raises(ValueError, match="order must be"):
            variogram_score(pred, target, order=-0.5)
        with pytest.raises(ValueError, match="order must be"):
            variogram_score(pred, target, order=True)
        with pytest.raises(ValueError, match="feature_weights must have shape"):
            variogram_score(pred, target, feature_weights=jnp.ones((3, 3)))
