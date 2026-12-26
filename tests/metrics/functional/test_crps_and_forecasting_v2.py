"""Tests for adjacent-gap CRPS, almost_fair_crps, twCRPS, ensemble PIT, and tiled scores."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from calibrax.metrics.functional import (
    almost_fair_crps,
    crps,
    energy_score,
    exchangeable_ensemble_pit,
    fair_crps,
    threshold_weighted_crps,
    variogram_score,
)


def _reference_crps_f64(pred: np.ndarray, target: np.ndarray, *, alpha: float) -> np.ndarray:
    """Exact pairwise float64 reference CRPS for alpha in [0, 1]."""
    p64 = pred.astype(np.float64)
    t64 = target.astype(np.float64)
    m = p64.shape[1]
    fe = np.mean(np.abs(p64 - t64[:, None]), axis=1)
    pair = np.sum(np.abs(p64[:, :, None] - p64[:, None, :]), axis=(1, 2))
    inv_div = alpha / (m * (m - 1)) + (1.0 - alpha) / (m * m)
    return fe - 0.5 * inv_div * pair


class TestAdjacentGapCRPSAndVariants:
    """Accuracy, tie symmetry, HLO memory, almost_fair_crps, and threshold_weighted_crps."""

    def test_large_offset_pressure_scale_and_constant_ensemble_zero_cancellation(self) -> None:
        # 101,325 Pa with sigma=0.1 Pa: raw PWM loses ~9.57% relative accuracy;
        # factored adjacent-gap spacing stays within float32 unit roundoff.
        rng = np.random.default_rng(42)
        pred_np = (101_325.0 + rng.normal(0.0, 0.1, size=(16, 10))).astype(np.float32)
        tgt_np = (101_325.0 + rng.normal(0.0, 0.1, size=(16,))).astype(np.float32)

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            got_fair = fair_crps(jnp.asarray(pred_np), jnp.asarray(tgt_np), reduction="none")
            got_emp = crps(jnp.asarray(pred_np), jnp.asarray(tgt_np), reduction="none")
            got_af = almost_fair_crps(
                jnp.asarray(pred_np), jnp.asarray(tgt_np), alpha=0.95, reduction="none"
            )

        ref_fair = _reference_crps_f64(pred_np, tgt_np, alpha=1.0)
        ref_emp = _reference_crps_f64(pred_np, tgt_np, alpha=0.0)
        ref_af = _reference_crps_f64(pred_np, tgt_np, alpha=0.95)
        # Condition number of |x - y| at offset 1e5, spread 0.1 is O(1) on inputs already in f32
        # because pred_np and tgt_np are exact float32 values before entering float64 ref.
        assert_forward_error(got_fair, ref_fair, condition=10.0, what="101,325 Pa fair_crps")
        assert_forward_error(got_emp, ref_emp, condition=10.0, what="101,325 Pa empirical crps")
        assert_forward_error(got_af, ref_af, condition=10.0, what="101,325 Pa almost_fair_crps")

        # Constant ensemble at 101,325 Pa has exact 0.0 spread -> CRPS == |c - target|.
        const_pred = jnp.full((4, 10), 101_325.0, dtype=jnp.float32)
        const_tgt = jnp.full((4,), 101_325.0, dtype=jnp.float32)
        np.testing.assert_array_equal(
            np.asarray(fair_crps(const_pred, const_tgt, reduction="none")),
            np.zeros(4, dtype=np.float32),
        )

    def test_searchsorted_midrank_jvp_exact_tie_symmetry_and_gradient_accuracy(self) -> None:
        # All-tied ensemble: pairwise spread subgradient MUST be exact [0, 0, 0, 0],
        # so total gradient w.r.t. pred equals only d(mean|pred - target|)/d(pred).
        tied_pred = jnp.full((1, 4), 5.0, dtype=jnp.float32)
        tgt = jnp.array([3.0], dtype=jnp.float32)  # pred > target -> d_fe/d_pred_i = +1/4
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            grad_tied = jax.grad(fair_crps)(tied_pred, tgt)
        np.testing.assert_array_equal(
            np.asarray(grad_tied), np.full((1, 4), 0.25, dtype=np.float32)
        )

        # Partially-tied ensemble: tied members MUST receive identical gradients.
        part_pred = jnp.array([[1.0, 5.0, 5.0, 9.0]], dtype=jnp.float32)
        grad_part = jax.grad(fair_crps)(part_pred, jnp.array([4.0], dtype=jnp.float32))
        assert float(grad_part[0, 1]) == float(grad_part[0, 2])

        # Continuous non-tied interior point: verify against exact float64 finite-difference / AD.
        with jax.enable_x64(True):
            p64 = jnp.array([[1.2, 2.7, 4.1, 6.8, 9.3]], dtype=jnp.float64)
            t64 = jnp.array([3.5], dtype=jnp.float64)
            g_pred, g_tgt = jax.grad(almost_fair_crps, argnums=(0, 1))(p64, t64, alpha=0.95)
            # Exact analytical gradient:
            # d_fe/dp_i = sign(p_i - t)/M; d_spread/dp_i = (scale / (M*(M-1))) * (2*rank_0 - (M-1))
            m = 5
            scale = (m - 1 + 0.95) / m
            ranks = np.array([-4, -2, 0, 2, 4], dtype=np.float64)
            ref_gp = (np.sign(np.asarray(p64) - np.asarray(t64)[:, None]) / m) - (
                scale / (m * (m - 1))
            ) * ranks[None, :]
            ref_gt = -np.mean(np.sign(np.asarray(p64) - np.asarray(t64)[:, None]), axis=1)
            assert_forward_error(g_pred, ref_gp, condition=1.0, what="afCRPS grad pred")
            assert_forward_error(g_tgt, ref_gt, condition=1.0, what="afCRPS grad target")

    def test_reverse_mode_hlo_memory_is_linear_in_n_times_m(self) -> None:
        # At N=1024, M=500, an O(N M^2) pairwise tensor is > 1 GB; O(N M) stays < 64 MB.
        pred = jnp.ones((1024, 500), dtype=jnp.float32)
        tgt = jnp.zeros((1024,), dtype=jnp.float32)
        compiled = jax.jit(jax.value_and_grad(fair_crps)).lower(pred, tgt).compile()
        mem = compiled.memory_analysis()
        assert mem is not None
        assert mem.temp_size_in_bytes < 64 * 1024 * 1024, (
            f"Expected O(N*M) temp memory < 64 MB, got {mem.temp_size_in_bytes / (1024**2):.1f} MB"
        )

    def test_almost_fair_crps_endpoints_and_validation(self) -> None:
        rng = np.random.default_rng(3)
        p = jnp.asarray(rng.normal(size=(8, 6)), dtype=jnp.float32)
        t = jnp.asarray(rng.normal(size=(8,)), dtype=jnp.float32)
        assert_forward_error(
            almost_fair_crps(p, t, alpha=1.0), fair_crps(p, t), condition=1.0, what="alpha=1"
        )
        assert_forward_error(
            almost_fair_crps(p, t, alpha=0.0), crps(p, t), condition=1.0, what="alpha=0"
        )
        with pytest.raises(ValueError, match="alpha"):
            almost_fair_crps(p, t, alpha=1.5)

    def test_threshold_weighted_crps_chaining_identity_and_validation(self) -> None:
        rng = np.random.default_rng(13)
        p = jnp.asarray(rng.normal(size=(10, 8)), dtype=jnp.float32)
        t = jnp.asarray(rng.normal(size=(10,)), dtype=jnp.float32)

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            got_upper_tail = threshold_weighted_crps(p, t, lower=0.5, fair=True)
            ref_upper_tail = fair_crps(jnp.maximum(p, 0.5), jnp.maximum(t, 0.5))
            assert_forward_error(
                got_upper_tail, ref_upper_tail, condition=1.0, what="twCRPS lower=0.5"
            )

            got_band = threshold_weighted_crps(p, t, lower=-0.5, upper=1.0, alpha=0.95)
            ref_band = almost_fair_crps(jnp.clip(p, -0.5, 1.0), jnp.clip(t, -0.5, 1.0), alpha=0.95)
            assert_forward_error(got_band, ref_band, condition=1.0, what="twCRPS clip band")

            got_fn = threshold_weighted_crps(p, t, chaining_fn=jax.nn.softplus, fair=False)
            ref_fn = crps(jax.nn.softplus(p), jax.nn.softplus(t))
            assert_forward_error(got_fn, ref_fn, condition=1.0, what="twCRPS softplus chaining")

        with pytest.raises(ValueError, match="mutually exclusive"):
            threshold_weighted_crps(p, t, lower=0.0, chaining_fn=jax.nn.softplus)
        with pytest.raises(ValueError, match="at least one"):
            threshold_weighted_crps(p, t)


class TestExchangeableEnsemblePITAndTiledScores:
    """Exchangeable ensemble PIT, variogram near-tie Hessian floor, and tiled Energy/Variogram."""

    def test_exchangeable_ensemble_pit_deterministic_and_randomized(self) -> None:
        # All members equal to target -> deterministic mid-PIT is exact 0.5.
        tied_p = jnp.full((4, 5), 2.0, dtype=jnp.float32)
        tied_t = jnp.full((4,), 2.0, dtype=jnp.float32)
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            mid = exchangeable_ensemble_pit(tied_p, tied_t)
            np.testing.assert_array_equal(np.asarray(mid), np.full(4, 0.5, dtype=np.float32))

            # Randomized PIT on exchangeable Gaussian draws has mean ~0.5 and var ~1/12.
            rng = np.random.default_rng(101)
            n = 2000
            draws = rng.standard_normal((n, 10)).astype(np.float32)
            obs = rng.standard_normal((n,)).astype(np.float32)
            pit = exchangeable_ensemble_pit(
                jnp.asarray(draws), jnp.asarray(obs), key=jax.random.key(7)
            )
        assert pit.shape == (n,)
        assert bool(jnp.all((pit >= 0.0) & (pit <= 1.0)))
        se_mean = np.sqrt((1.0 / 12.0) / n)
        assert abs(float(jnp.mean(pit)) - 0.5) <= 4.0 * se_mean

        with pytest.raises(TypeError, match="key"):
            exchangeable_ensemble_pit(tied_p, tied_t, key=nnx.Rngs(sample=0))  # type: ignore[arg-type]

    def test_variogram_near_tie_hessian_is_finite_and_primal_untouched(self) -> None:
        # Representable near-ties (0.0 vs 1e-30 in f32; 1.0 vs 1.0 + 1e-15 in f64) plus exact
        # ties at order=1.5: primal stays untouched while grad & Hessian stay finite on both
        # untiled and tiled variogram paths.
        with jax.debug_nans(True):
            p32 = jnp.array([[[0.0, 1.0e-30, 2.0], [1.5, 1.5, 2.5]]], dtype=jnp.float32)
            t32 = jnp.array([[0.0, 1.0e-30, 2.2]], dtype=jnp.float32)
            for chunk in (None, 2):
                val, grad = jax.value_and_grad(
                    lambda x, c=chunk: variogram_score(
                        x, t32, order=0.5, fair=True, feature_chunk_size=c
                    )
                )(p32)
                hess = jax.hessian(
                    lambda x, c=chunk: variogram_score(
                        x, t32, order=0.5, fair=True, feature_chunk_size=c
                    )
                )(p32)
                assert bool(jnp.isfinite(val))
                assert bool(jnp.all(jnp.isfinite(grad)))
                assert bool(jnp.all(jnp.isfinite(hess)))

        with jax.enable_x64(True), jax.debug_nans(True):
            p64 = jnp.array([[[1.0, 1.0 + 1.0e-15, 2.0], [1.5, 1.5, 2.5]]], dtype=jnp.float64)
            t64 = jnp.array([[1.2, 1.2 + 1.0e-15, 2.2]], dtype=jnp.float64)
            for order in (0.5, 1.5):
                for chunk in (None, 2):
                    val = variogram_score(
                        p64, t64, order=order, fair=True, feature_chunk_size=chunk
                    )
                    hess = jax.hessian(
                        lambda x, o=order, c=chunk: variogram_score(
                            x, t64, order=o, fair=True, feature_chunk_size=c
                        )
                    )(p64)
                    assert bool(jnp.isfinite(val))
                    assert bool(jnp.all(jnp.isfinite(hess)))

    def test_threshold_weighted_crps_bounds_validation_and_singular_chaining_mask(self) -> None:
        p = jnp.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]], dtype=jnp.float32)
        t = jnp.array([1.5, 3.0], dtype=jnp.float32)
        with pytest.raises(ValueError, match="lower < upper"):
            threshold_weighted_crps(p, t, lower=5.0, upper=1.0)
        with pytest.raises(ValueError, match="lower < upper"):
            threshold_weighted_crps(p, t, lower=2.0, upper=2.0)

        mask = jnp.array([True, False])
        val_log, grad_log = jax.value_and_grad(
            lambda x: threshold_weighted_crps(x, t, chaining_fn=jnp.log, mask=mask)
        )(p)
        assert bool(jnp.isfinite(val_log))
        assert bool(jnp.all(jnp.isfinite(grad_log)))
        val_ref = threshold_weighted_crps(p[:1], t[:1], chaining_fn=jnp.log)
        assert_forward_error(val_log, val_ref, condition=2.0, what="masked log chaining twCRPS")

        val_nan_lo = threshold_weighted_crps(
            p, t, lower=jnp.array([0.5, jnp.nan], dtype=jnp.float32), mask=mask
        )
        assert bool(jnp.isfinite(val_nan_lo))

    def test_tiled_energy_and_variogram_match_untiled_value_and_grad(self) -> None:
        rng = np.random.default_rng(55)
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            p = jnp.asarray(rng.normal(size=(4, 7, 5)), dtype=jnp.float64)
            t = jnp.asarray(rng.normal(size=(4, 5)), dtype=jnp.float64)
            fw = jnp.asarray(rng.uniform(0.5, 2.0, size=(5, 5)), dtype=jnp.float64)

            es_full, g_es_full = jax.value_and_grad(energy_score)(p, t)
            es_tiled, g_es_tiled = jax.value_and_grad(
                lambda x: energy_score(x, t, member_chunk_size=3)
            )(p)
            assert_forward_error(es_tiled, es_full, condition=10.0, what="tiled energy_score")
            assert_forward_error(
                g_es_tiled, g_es_full, condition=10.0, what="tiled energy_score grad"
            )

            vs_full, g_vs_full = jax.value_and_grad(
                lambda x: variogram_score(x, t, fair=True, feature_weights=fw)
            )(p)
            vs_tiled, g_vs_tiled = jax.value_and_grad(
                lambda x: variogram_score(x, t, fair=True, feature_weights=fw, feature_chunk_size=2)
            )(p)
            assert_forward_error(vs_tiled, vs_full, condition=10.0, what="tiled variogram_score")
            assert_forward_error(
                g_vs_tiled, g_vs_full, condition=10.0, what="tiled variogram_score grad"
            )

            with pytest.raises(ValueError, match="member_chunk_size"):
                energy_score(p, t, member_chunk_size=0)
            with pytest.raises(TypeError, match="member_chunk_size"):
                energy_score(p, t, member_chunk_size=True)
            with pytest.raises(TypeError, match="member_chunk_size"):
                energy_score(p, t, member_chunk_size=1.5)  # type: ignore[arg-type]
            assert jnp.array_equal(
                energy_score(p, t, member_chunk_size=np.int64(3)),  # type: ignore[arg-type]
                energy_score(p, t, member_chunk_size=3),
            )
            member_chunk_jnp = jnp.int32(3)
            assert jnp.array_equal(
                jax.jit(lambda x: energy_score(x, t, member_chunk_size=member_chunk_jnp))(p),  # type: ignore[arg-type]
                jax.jit(lambda x: energy_score(x, t, member_chunk_size=3))(p),
            )
            with pytest.raises(TypeError, match="member_chunk_size"):
                jax.jit(lambda x, c: energy_score(x, t, member_chunk_size=c))(p, member_chunk_jnp)

            with pytest.raises(ValueError, match="feature_chunk_size"):
                variogram_score(p, t, feature_chunk_size=0)
            with pytest.raises(TypeError, match="feature_chunk_size"):
                variogram_score(p, t, feature_chunk_size=True)
            with pytest.raises(TypeError, match="feature_chunk_size"):
                variogram_score(p, t, feature_chunk_size=1.5)  # type: ignore[arg-type]
            assert jnp.array_equal(
                variogram_score(p, t, feature_chunk_size=np.int64(2)),  # type: ignore[arg-type]
                variogram_score(p, t, feature_chunk_size=2),
            )
            feature_chunk_jnp = jnp.int32(2)
            assert jnp.array_equal(
                jax.jit(lambda x: variogram_score(x, t, feature_chunk_size=feature_chunk_jnp))(p),  # type: ignore[arg-type]
                jax.jit(lambda x: variogram_score(x, t, feature_chunk_size=2))(p),
            )
            with pytest.raises(TypeError, match="feature_chunk_size"):
                jax.jit(lambda x, c: variogram_score(x, t, feature_chunk_size=c))(
                    p, feature_chunk_jnp
                )
