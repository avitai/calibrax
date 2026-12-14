"""TDD tests for f_survival, benjamini_yekutieli_adjust, and target_decoy_qvalues."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import f as f_dist, false_discovery_control
from substrax.testing import TraceCounter

from calibrax.statistics import (
    benjamini_hochberg_adjust,
    benjamini_yekutieli_adjust,
    f_survival,
    target_decoy_qvalues,
)


class TestFSurvival:
    """Pure-JAX F-distribution survival function verified against scipy.stats.f."""

    def test_matches_scipy_float64_with_loc_and_scale(self) -> None:
        """Matches ``scipy.stats.f.sf`` across wide F, dfn, dfd, loc, and scale in float64."""
        with jax.enable_x64(True):
            xs = jnp.asarray([-1.0, 0.0, 0.12, 0.5, 1.0, 3.5, 12.0, 100.0, 1e4], dtype=jnp.float64)
            for dfn, dfd, loc, scale in [
                (2.0, 5.0, 0.0, 1.0),
                (5.0, 4.0, 0.12, 1.0),
                (1.5, 12.5, 0.05, 2.5),
            ]:
                got = np.asarray(f_survival(xs, dfn, dfd, loc=loc, scale=scale))
                ref = f_dist.sf(np.asarray(xs), dfn, dfd, loc=loc, scale=scale)
                np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)

    def test_float32_accuracy_and_jit_vmap_compatibility(self) -> None:
        """Preserves float32 dtype, compiles once, and agrees with scipy within float32 bounds."""
        xs = jnp.asarray([0.0, 0.5, 2.0, 10.0, 50.0], dtype=jnp.float32)
        counter = TraceCounter()
        run = jax.jit(counter.wrap(lambda arr: f_survival(arr, 5.0, 4.0, loc=0.12)))
        with counter.expect(new_traces=1):
            got = run(xs)
        with counter.expect(new_traces=0):
            _ = run(xs + 0.1)
        assert got.dtype == jnp.float32
        ref = f_dist.sf(np.asarray(xs, dtype=np.float64), 5.0, 4.0, loc=0.12)
        np.testing.assert_allclose(np.asarray(got), ref, rtol=5e-6, atol=1e-6)

        batched = jax.vmap(lambda row: f_survival(row, 4.0, 8.0))(jnp.stack([xs, xs + 1.0]))
        assert batched.shape == (2, 5)

    def test_gradient_matches_negative_f_pdf_and_has_no_nan_at_boundary(self) -> None:
        """``-d/dx f_survival(x)`` equals ``scipy.stats.f.pdf(x)`` with finite zero grad at ``x <= loc``."""
        with jax.enable_x64(True):
            dfn, dfd, loc, scale = 5.0, 6.0, 0.12, 1.5
            pts = jnp.asarray([0.5, 1.5, 4.0, 15.0], dtype=jnp.float64)
            grads = jax.vmap(lambda x: jax.grad(f_survival)(x, dfn, dfd, loc=loc, scale=scale))(pts)
            ref_pdf = f_dist.pdf(np.asarray(pts), dfn, dfd, loc=loc, scale=scale)
            np.testing.assert_allclose(-np.asarray(grads), ref_pdf, rtol=1e-10, atol=1e-12)

            grad_below = jax.grad(f_survival)(
                jnp.asarray(-0.5, dtype=jnp.float64), dfn, dfd, loc=loc, scale=scale
            )
            assert np.isfinite(float(grad_below))
            assert float(grad_below) == 0.0

    def test_invalid_parameters_and_infinities(self) -> None:
        """Non-positive df/scale or NaN return NaN; ``+inf`` returns ``0.0``."""
        with jax.enable_x64(True):
            assert float(f_survival(jnp.inf, 5.0, 4.0)) == 0.0
            assert float(f_survival(-jnp.inf, 5.0, 4.0)) == 1.0
            assert np.isnan(float(f_survival(jnp.nan, 5.0, 4.0)))
            assert np.isnan(float(f_survival(2.0, 0.0, 4.0)))
            assert np.isnan(float(f_survival(2.0, 5.0, -1.0)))
            assert np.isnan(float(f_survival(2.0, 5.0, 4.0, scale=0.0)))


class TestBenjaminiYekutieliAdjust:
    """Step-up Benjamini-Yekutieli (2001) FDR-adjusted p-values."""

    def test_matches_scipy_false_discovery_control_by_float64(self) -> None:
        """Exact match to ``scipy.stats.false_discovery_control(..., method='by')``."""
        with jax.enable_x64(True):
            p = jnp.asarray([0.001, 0.04, 0.003, 0.25, 0.02, 0.8, 0.003], dtype=jnp.float64)
            got = np.asarray(benjamini_yekutieli_adjust(p))
            ref = false_discovery_control(np.asarray(p), method="by")
            np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-15)

            # BY q-values always dominate BH q-values.
            bh = np.asarray(benjamini_hochberg_adjust(p))
            assert np.all(got >= bh - 1e-15)

    def test_jit_vmap_empty_and_invalid_propagation(self) -> None:
        """Supports jit/vmap, preserves empty shape, and propagates NaN on invalid inputs."""
        p_batch = jnp.asarray([[0.01, 0.2, 0.05], [0.5, 0.001, 0.9]], dtype=jnp.float32)
        q_batch = jax.jit(jax.vmap(benjamini_yekutieli_adjust))(p_batch)
        assert q_batch.shape == (2, 3)
        assert q_batch.dtype == jnp.float32

        empty = benjamini_yekutieli_adjust(jnp.zeros((0,), dtype=jnp.float32))
        assert empty.shape == (0,)

        bad = benjamini_yekutieli_adjust(jnp.asarray([0.1, -0.05, 0.5], dtype=jnp.float32))
        assert bool(jnp.all(jnp.isnan(bad)))


class TestTargetDecoyQValues:
    """Empirical target-decoy q-value estimator with conservative tie handling."""

    def test_exact_manual_reference_and_knockoff_plus_pseudocount(self) -> None:
        """Matches exact step-up ``min_{r >= k} pi0 * (D(tau_r) + c) / max(T(tau_r), 1)``."""
        with jax.enable_x64(True):
            # Sorted descending:
            # score:  10(T), 8(T), 7(D), 5(T), 4(T), 2(D), 1(T)
            # D:        0     0     1     1     1     2     2
            # T:        1     2     2     3     4     4     5
            # FDP(c=0): 0    0    1/2   1/3   1/4   2/4   2/5
            # q(c=0):   0    0    1/4   1/4   1/4   2/5   2/5
            scores = jnp.asarray([5.0, 10.0, 2.0, 8.0, 1.0, 7.0, 4.0], dtype=jnp.float64)
            is_decoy = jnp.asarray([False, False, True, False, False, True, False])
            got = np.asarray(target_decoy_qvalues(scores, is_decoy))
            expected = np.asarray([0.25, 0.0, 0.4, 0.0, 0.4, 0.25, 0.25], dtype=np.float64)
            np.testing.assert_allclose(got, expected, rtol=1e-14, atol=1e-15)

            # Barber-Candes knockoff+ (pseudo_count=1.0):
            # FDP(c=1): 1/1, 1/2, 2/2, 2/3, 2/4, 3/4, 3/5
            # q(c=1):   1/2, 1/2, 1/2, 1/2, 1/2, 3/5, 3/5
            got_kp = np.asarray(target_decoy_qvalues(scores, is_decoy, pseudo_count=1.0))
            expected_kp = np.asarray([0.5, 0.5, 0.6, 0.5, 0.6, 0.5, 0.5], dtype=np.float64)
            np.testing.assert_allclose(got_kp, expected_kp, rtol=1e-14, atol=1e-15)

    def test_conservative_tie_handling_and_lower_is_better(self) -> None:
        """Tied targets and decoys share full-group counts; ``higher_is_better=False`` mirrors."""
        with jax.enable_x64(True):
            # Target and decoy tied at score 5.0: both must see D=1, T=1 -> FDP=1.0.
            scores = jnp.asarray([5.0, 5.0, 1.0], dtype=jnp.float64)
            is_decoy = jnp.asarray([False, True, False])
            q_hi = np.asarray(target_decoy_qvalues(scores, is_decoy, higher_is_better=True))
            # At tau=5.0: D=1, T=1 -> 1.0; at tau=1.0: D=1, T=2 -> 0.5 -> monotone min = 0.5.
            np.testing.assert_allclose(q_hi, [0.5, 0.5, 0.5], rtol=1e-14, atol=1e-15)

            # Tie at bottom (only one target at top, tied target+decoy at 2.0):
            scores2 = jnp.asarray([10.0, 2.0, 2.0], dtype=jnp.float64)
            is_decoy2 = jnp.asarray([False, False, True])
            q2 = np.asarray(target_decoy_qvalues(scores2, is_decoy2, higher_is_better=True))
            np.testing.assert_allclose(q2, [0.0, 0.5, 0.5], rtol=1e-14, atol=1e-15)

            # Lower-is-better (e.g. p-values) equals higher-is-better on negated scores.
            q_lo = np.asarray(target_decoy_qvalues(-scores2, is_decoy2, higher_is_better=False))
            np.testing.assert_allclose(q_lo, q2, rtol=1e-14, atol=1e-15)

    def test_jit_vmap_nan_and_validation(self) -> None:
        """Works under jit/vmap, propagates NaN scores, and rejects invalid pi0/pseudo_count."""
        scores = jnp.asarray([[10.0, 5.0, 2.0], [1.0, 8.0, 3.0]], dtype=jnp.float32)
        decoys = jnp.asarray([[False, True, False], [True, False, False]])
        q = jax.jit(jax.vmap(target_decoy_qvalues))(scores, decoys)
        assert q.shape == (2, 3)
        assert q.dtype == jnp.float32

        nan_q = target_decoy_qvalues(
            jnp.asarray([1.0, jnp.nan, 3.0], dtype=jnp.float32),
            jnp.asarray([False, True, False]),
        )
        assert bool(jnp.all(jnp.isnan(nan_q)))

        with pytest.raises(ValueError, match="pi0"):
            target_decoy_qvalues(scores[0], decoys[0], pi0=0.0)
        with pytest.raises(ValueError, match="pseudo_count"):
            target_decoy_qvalues(scores[0], decoys[0], pseudo_count=-1.0)
