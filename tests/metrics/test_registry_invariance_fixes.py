"""Scale- and offset-invariance tests for metrics flagged by registry conformance (#164).

Covers SPD distances under asymmetric factor pairs, relative H1 errors under extreme
scales and zero targets, offset-invariant values and gradients for Fréchet feature
distance, RAE / macro RAE, RMSD, E-AURC, spread-skill ratio, and sliced Wasserstein,
including masks, weights, ``jax.grad``, and ``jax.vmap``.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics.functional.divergence import sliced_wasserstein
from calibrax.metrics.functional.forecasting import spread_skill_ratio
from calibrax.metrics.functional.generative import frechet_feature_distance
from calibrax.metrics.functional.geometric import pairwise_rmsd, rmsd
from calibrax.metrics.functional.manifold import (
    spd_affine_invariant_distance,
    spd_log_euclidean_distance,
)
from calibrax.metrics.functional.regression import (
    macro_relative_absolute_error,
    per_sample_relative_h1,
    relative_absolute_error,
    relative_h1_error,
)
from calibrax.metrics.functional.uncertainty import excess_aurc


def _grid_f64(arr: np.ndarray) -> np.ndarray:
    """Snap values onto a 1/16 grid so float32 offsets up to 1e6 are exact."""
    return np.round(arr.astype(np.float64) * 16.0) / 16.0


def _spd_pair() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1640)
    a_raw = rng.normal(size=(4, 4))
    b_raw = rng.normal(size=(4, 4))
    a = a_raw @ a_raw.T + 4.0 * np.eye(4)
    b = b_raw @ b_raw.T + 4.0 * np.eye(4)
    return a.astype(np.float32), b.astype(np.float32)


class TestSpdIndependentScaling:
    """SPD distances remain accurate under independent power-of-two scaling."""

    @pytest.mark.parametrize(
        ("scale_a", "scale_b"),
        [(1e-9, 1e-9), (1e-9, 1.0), (1.0, 1e9), (1e-30, 1e30)],
    )
    @pytest.mark.parametrize(
        ("name", "fn"),
        [
            ("spd_log_euclidean_distance", spd_log_euclidean_distance),
            ("spd_affine_invariant_distance", spd_affine_invariant_distance),
        ],
    )
    def test_spd_distances_asymmetric_scale_pairs_value_and_grad(
        self,
        name: str,
        fn: Callable[[jax.Array, jax.Array], jax.Array],
        scale_a: float,
        scale_b: float,
    ) -> None:
        a, b = _spd_pair()
        with jax.enable_x64(True):
            a64 = jnp.asarray(a, dtype=jnp.float64) * np.float64(scale_a)
            b64 = jnp.asarray(b, dtype=jnp.float64) * np.float64(scale_b)
            ref_val = np.asarray(fn(a64, b64), dtype=np.float64)
            cond_val = float(mixed_condition_number(fn, a64, b64))
            ref_grad = np.asarray(jax.grad(fn, argnums=0)(a64, b64), dtype=np.float64)
            cond_grad = float(mixed_condition_number(jax.grad(fn, argnums=0), a64, b64))
        a32 = jnp.asarray(a * np.float32(scale_a), dtype=jnp.float32)
        b32 = jnp.asarray(b * np.float32(scale_b), dtype=jnp.float32)
        got_val = jax.jit(fn)(a32, b32)
        assert_forward_error(
            got_val, ref_val, condition=max(cond_val, 1.0), what=f"{name} ({scale_a}, {scale_b})"
        )
        got_grad = jax.jit(jax.grad(fn, argnums=0))(a32, b32)
        assert bool(jnp.all(jnp.isfinite(got_grad)))
        assert_forward_error(
            got_grad,
            ref_grad,
            condition=max(cond_grad, 1.0),
            what=f"grad({name}) ({scale_a}, {scale_b})",
        )

    def test_spd_distances_vmap_over_scaled_batch(self) -> None:
        a, b = _spd_pair()
        scales = jnp.array([1e-30, 1e-9, 1.0, 1e20], dtype=jnp.float32)
        a_batch = a[None, :, :] * scales[:, None, None]
        b_batch = b[None, :, :] * scales[:, None, None]
        for fn in (spd_log_euclidean_distance, spd_affine_invariant_distance):
            got = jax.vmap(fn)(a_batch, b_batch)
            ref = fn(jnp.asarray(a), jnp.asarray(b))
            assert bool(jnp.all(jnp.isfinite(got)))
            assert_forward_error(
                got,
                jnp.broadcast_to(ref, got.shape),
                condition=10.0,
                what=f"vmap({fn.__name__})",
            )


class TestRelativeH1ScalingAndZeroTargets:
    """per_sample_relative_h1 and relative_h1_error follow per_sample_relative_l2 rules."""

    @pytest.mark.parametrize("scale", [1e-30, 1e-20, 1.0, 1e20, 1e30])
    def test_relative_h1_scales_value_grad_and_quadrature_weights(self, scale: float) -> None:
        rng = np.random.default_rng(1641)
        p = rng.normal(size=(3, 8)).astype(np.float32)
        t = rng.normal(size=(3, 8)).astype(np.float32)
        gp = rng.normal(size=(3, 8, 2)).astype(np.float32)
        gt = rng.normal(size=(3, 8, 2)).astype(np.float32)
        w = np.linspace(0.5, 2.0, 8, dtype=np.float32)
        with jax.enable_x64(True):
            p64, t64 = jnp.asarray(p, jnp.float64), jnp.asarray(t, jnp.float64)
            gp64, gt64 = jnp.asarray(gp, jnp.float64), jnp.asarray(gt, jnp.float64)
            w64 = jnp.asarray(w, jnp.float64)
            ref_ps = np.asarray(
                per_sample_relative_h1(p64, t64, gp64, gt64, quadrature_weights=w64),
                dtype=np.float64,
            )
            cond_ps = float(
                mixed_condition_number(
                    lambda a, b, ga, gb: per_sample_relative_h1(
                        a, b, ga, gb, quadrature_weights=w64
                    ),
                    p64,
                    t64,
                    gp64,
                    gt64,
                )
            )
            ref_g = np.asarray(
                jax.grad(lambda a: relative_h1_error(a, t64, gp64, gt64, quadrature_weights=w64))(
                    p64
                ),
                dtype=np.float64,
            )
            cond_g = float(
                mixed_condition_number(
                    jax.grad(
                        lambda a: relative_h1_error(a, t64, gp64, gt64, quadrature_weights=w64)
                    ),
                    p64,
                )
            )
        s = np.float32(scale)
        ps = jnp.asarray(p * s)
        ts = jnp.asarray(t * s)
        gps = jnp.asarray(gp * s)
        gts = jnp.asarray(gt * s)
        ws = jnp.asarray(w * s)
        got_ps = jax.jit(
            lambda a, b, ga, gb, q: per_sample_relative_h1(a, b, ga, gb, quadrature_weights=q)
        )(ps, ts, gps, gts, ws)
        assert_forward_error(
            got_ps, ref_ps, condition=max(cond_ps, 1.0), what=f"per_sample_relative_h1@{scale}"
        )
        got_g = jax.jit(
            jax.grad(lambda a: relative_h1_error(a, ts, gps, gts, quadrature_weights=ws))
        )(ps)
        assert_forward_error(
            got_g * s,
            ref_g,
            condition=max(cond_g, 1.0),
            what=f"grad(relative_h1_error)@{scale}",
        )

    def test_relative_h1_zero_and_tiny_target_and_vmap(self) -> None:
        pred = jnp.ones((2, 4), dtype=jnp.float32)
        zeros = jnp.zeros((2, 4), dtype=jnp.float32)
        tiny = jnp.full((2, 4), 1e-25, dtype=jnp.float32)
        grads = jnp.zeros((2, 4, 2), dtype=jnp.float32)

        assert bool(jnp.all(jnp.isnan(per_sample_relative_h1(pred, zeros, grads, grads))))
        g_zero = jax.grad(lambda a: relative_h1_error(a, zeros, grads, grads))(pred)
        assert bool(jnp.all(g_zero == 0.0))

        got_tiny = per_sample_relative_h1(pred, tiny, grads, grads)
        assert_forward_error(
            got_tiny, np.full((2,), 1e25, dtype=np.float64), condition=2.0, what="tiny H1 target"
        )

        # vmap across batch of problems
        batched = jax.vmap(lambda a, b: relative_h1_error(a, b, grads, grads))(
            jnp.stack([pred, pred * 2.0]), jnp.stack([pred * 0.5, pred * 0.5])
        )
        assert_forward_error(
            batched,
            np.array([1.0, 3.0], dtype=np.float64),
            condition=2.0,
            what="vmap(relative_h1_error)",
        )

    @pytest.mark.parametrize("scale", [1e-30, 1e-20, 1.0, 1e20, 1e30])
    def test_relative_h1_negative_quadrature_weights_triangle_rule(self, scale: float) -> None:
        """Degree-3 4-point triangle rule with negative weight (-27, 25, 25, 25)/48 stays accurate."""
        # Reference triangle vertices (0, 0), (1, 0), (0, 1); degree-3 nodes:
        # centroid (1/3, 1/3) with weight -27/48, and (0.6, 0.2), (0.2, 0.6), (0.2, 0.2) with 25/48.
        pts = np.array([[1.0 / 3.0, 1.0 / 3.0], [0.6, 0.2], [0.2, 0.6], [0.2, 0.2]])
        x, y = pts[:, 0], pts[:, 1]
        # Smooth linear/quadratic fields so both weighted H1 integrals are strictly positive.
        t_val = np.stack([1.0 + 0.5 * x + 0.75 * y, 0.5 + x**2 + 0.5 * y**2]).astype(np.float32)
        p_val = np.stack([1.25 + 0.8 * x + 0.4 * y, 0.75 + 1.2 * x**2 + 0.3 * y**2]).astype(
            np.float32
        )
        gt_val = np.stack(
            [
                np.column_stack([np.full(4, 0.5), np.full(4, 0.75)]),
                np.column_stack([2.0 * x, y]),
            ]
        ).astype(np.float32)
        gp_val = np.stack(
            [
                np.column_stack([np.full(4, 0.8), np.full(4, 0.4)]),
                np.column_stack([2.4 * x, 0.6 * y]),
            ]
        ).astype(np.float32)
        tri_w = (np.array([-27.0, 25.0, 25.0, 25.0]) / 48.0).astype(np.float32)

        with jax.enable_x64(True):
            p64, t64 = jnp.asarray(p_val, jnp.float64), jnp.asarray(t_val, jnp.float64)
            gp64, gt64 = jnp.asarray(gp_val, jnp.float64), jnp.asarray(gt_val, jnp.float64)
            w64 = jnp.asarray(np.array([-27.0, 25.0, 25.0, 25.0]) / 48.0, jnp.float64)

            def _exact_signed_rel_h1(
                a: jax.Array, b: jax.Array, ga: jax.Array, gb: jax.Array
            ) -> jax.Array:
                se = jnp.sum(w64 * (jnp.square(a - b) + jnp.sum(jnp.square(ga - gb), axis=-1)), 1)
                st = jnp.sum(w64 * (jnp.square(b) + jnp.sum(jnp.square(gb), axis=-1)), 1)
                return jnp.sqrt(se / st)

            ref_ps = np.asarray(_exact_signed_rel_h1(p64, t64, gp64, gt64), dtype=np.float64)
            cond_ps = float(mixed_condition_number(_exact_signed_rel_h1, p64, t64, gp64, gt64))
            ref_g = np.asarray(
                jax.grad(lambda a: jnp.mean(_exact_signed_rel_h1(a, t64, gp64, gt64)))(p64),
                dtype=np.float64,
            )
            cond_g = float(
                mixed_condition_number(
                    jax.grad(lambda a: jnp.mean(_exact_signed_rel_h1(a, t64, gp64, gt64))), p64
                )
            )

        s = np.float32(scale)
        ps = jnp.asarray(p_val * s)
        ts = jnp.asarray(t_val * s)
        gps = jnp.asarray(gp_val * s)
        gts = jnp.asarray(gt_val * s)
        ws = jnp.asarray(tri_w)
        got_ps = jax.jit(
            lambda a, b, ga, gb, q: per_sample_relative_h1(a, b, ga, gb, quadrature_weights=q)
        )(ps, ts, gps, gts, ws)
        assert_forward_error(
            got_ps,
            ref_ps,
            condition=max(cond_ps, 1.0),
            what=f"per_sample_relative_h1 triangle rule@{scale}",
        )
        got_g = jax.jit(
            jax.grad(lambda a: relative_h1_error(a, ts, gps, gts, quadrature_weights=ws))
        )(ps)
        assert_forward_error(
            got_g * s,
            ref_g,
            condition=max(cond_g, 1.0),
            what=f"grad(relative_h1_error) triangle rule@{scale}",
        )

        if scale == 1.0:
            zeros = jnp.zeros_like(ts)
            zgrads = jnp.zeros_like(gts)
            assert bool(
                jnp.all(
                    jnp.isnan(per_sample_relative_h1(ps, zeros, gps, zgrads, quadrature_weights=ws))
                )
            )
            g_zero = jax.grad(
                lambda a: relative_h1_error(a, zeros, gps, zgrads, quadrature_weights=ws)
            )(ps)
            assert bool(jnp.all(g_zero == 0.0))

            ones = jnp.ones((1, 4), dtype=jnp.float32)
            tiny = jnp.full((1, 4), 1e-25, dtype=jnp.float32)
            zg = jnp.zeros((1, 4, 2), dtype=jnp.float32)
            got_tiny = per_sample_relative_h1(ones, tiny, zg, zg, quadrature_weights=ws)
            assert_forward_error(
                got_tiny,
                np.array([1e25], dtype=np.float64),
                condition=2.0,
                what="tiny target triangle rule",
            )

    def test_relative_h1_negative_error_sum_returns_nan_with_zero_gradient(self) -> None:
        """Error only at the negative-weight node gives NaN with zero gradient (eager and jit)."""
        target = jnp.ones((1, 4), dtype=jnp.float32)
        pred = jnp.array([[2.0, 1.0, 1.0, 1.0]], dtype=jnp.float32)
        zgrads = jnp.zeros((1, 4, 2), dtype=jnp.float32)
        tri_w = jnp.asarray(np.array([-27.0, 25.0, 25.0, 25.0]) / 48.0, dtype=jnp.float32)

        def _per_sample(a: jax.Array) -> jax.Array:
            return per_sample_relative_h1(a, target, zgrads, zgrads, quadrature_weights=tri_w)

        def _mean_err(a: jax.Array) -> jax.Array:
            return relative_h1_error(a, target, zgrads, zgrads, quadrature_weights=tri_w)

        for label, ps_fn, grad_fn in (
            ("eager", _per_sample, jax.grad(_mean_err)),
            ("jit", jax.jit(_per_sample), jax.jit(jax.grad(_mean_err))),
        ):
            val = ps_fn(pred)
            grad = grad_fn(pred)
            assert bool(jnp.all(jnp.isnan(val))), f"{label}: expected NaN, got {val!r}"
            assert bool(jnp.all(grad == 0.0)), f"{label}: expected zero gradient, got {grad!r}"


class TestOffsetInvarianceValueGradMaskVmap:
    """Offset-invariance checks (value, grad, masks, weights, vmap) for newly fixed metrics."""

    @pytest.mark.parametrize("offset", [1e5, 1e6])
    def test_frechet_feature_distance_offset_value_grad_and_vmap(self, offset: float) -> None:
        rng = np.random.default_rng(1642)
        real = _grid_f64(rng.normal(size=(24, 4)))
        gen = _grid_f64(rng.normal(size=(24, 4)) + 0.5)
        with jax.enable_x64(True):
            r64, g64 = jnp.asarray(real, jnp.float64), jnp.asarray(gen, jnp.float64)
            ref_val = np.asarray(frechet_feature_distance(r64, g64), dtype=np.float64)
            cond_val = float(mixed_condition_number(frechet_feature_distance, r64, g64))
            ref_g = np.asarray(
                jax.grad(frechet_feature_distance, argnums=0)(r64, g64), dtype=np.float64
            )
            cond_g = float(
                mixed_condition_number(jax.grad(frechet_feature_distance, argnums=0), r64, g64)
            )
        r32 = jnp.asarray((real + offset).astype(np.float32))
        g32 = jnp.asarray((gen + offset).astype(np.float32))
        assert_forward_error(
            jax.jit(frechet_feature_distance)(r32, g32),
            ref_val,
            condition=max(cond_val, 1.0),
            what=f"frechet_feature_distance+{offset}",
        )
        assert_forward_error(
            jax.jit(jax.grad(frechet_feature_distance, argnums=0))(r32, g32),
            ref_g,
            condition=max(cond_g, 1.0),
            what=f"grad(frechet_feature_distance)+{offset}",
        )
        batched = jax.vmap(frechet_feature_distance)(jnp.stack([r32, g32]), jnp.stack([g32, r32]))
        assert_forward_error(
            batched,
            np.array([float(ref_val), float(ref_val)], dtype=np.float64),
            condition=max(cond_val, 1.0),
            what=f"vmap(frechet_feature_distance)+{offset}",
        )

    @pytest.mark.parametrize("offset", [1e5, 1e6])
    def test_rae_and_macro_rae_offset_mask_grad_vmap(self, offset: float) -> None:
        rng = np.random.default_rng(1643)
        p = _grid_f64(rng.normal(size=(24, 3)))
        t = _grid_f64(rng.normal(size=(24, 3)) + 0.25)
        mask = np.ones((24, 3), dtype=bool)
        mask[0, :] = False
        mask[5, 1] = False
        p_poison = p.copy()
        t_poison = t.copy()
        p_poison[0, 0] = np.nan
        t_poison[5, 1] = 1e30

        with jax.enable_x64(True):
            p64, t64 = jnp.asarray(p, jnp.float64), jnp.asarray(t, jnp.float64)
            m_j = jnp.asarray(mask)
            ref_rae = np.asarray(relative_absolute_error(p64[:, 0], t64[:, 0], mask=m_j[:, 0]))
            cond_rae = float(
                mixed_condition_number(
                    lambda a, b: relative_absolute_error(a, b, mask=m_j[:, 0]),
                    p64[:, 0],
                    t64[:, 0],
                )
            )
            ref_g = np.asarray(
                jax.grad(lambda b: relative_absolute_error(p64[:, 0], b, mask=m_j[:, 0]))(t64[:, 0])
            )
            cond_g = float(
                mixed_condition_number(
                    jax.grad(lambda b: relative_absolute_error(p64[:, 0], b, mask=m_j[:, 0])),
                    t64[:, 0],
                )
            )
            ref_macro = np.asarray(macro_relative_absolute_error(p64, t64, mask=m_j))
            cond_macro = float(
                mixed_condition_number(
                    lambda a, b: macro_relative_absolute_error(a, b, mask=m_j), p64, t64
                )
            )

        p32 = jnp.asarray((p_poison + offset).astype(np.float32))
        t32 = jnp.asarray((t_poison + offset).astype(np.float32))
        m_j = jnp.asarray(mask)
        assert_forward_error(
            jax.jit(lambda a, b: relative_absolute_error(a, b, mask=m_j[:, 0]))(
                p32[:, 0], t32[:, 0]
            ),
            ref_rae,
            condition=max(cond_rae, 1.0),
            what=f"rae+mask+{offset}",
        )
        got_g = jax.jit(jax.grad(lambda b: relative_absolute_error(p32[:, 0], b, mask=m_j[:, 0])))(
            t32[:, 0]
        )
        assert bool(jnp.all(jnp.isfinite(got_g)))
        assert float(got_g[0]) == 0.0
        assert_forward_error(
            got_g, ref_g, condition=max(cond_g, 1.0), what=f"grad(rae)+mask+{offset}"
        )
        assert_forward_error(
            jax.jit(lambda a, b: macro_relative_absolute_error(a, b, mask=m_j))(p32, t32),
            ref_macro,
            condition=max(cond_macro, 1.0),
            what=f"macro_rae+mask+{offset}",
        )
        vmap_rae = jax.vmap(
            lambda a, b, m: relative_absolute_error(a, b, mask=m), in_axes=(1, 1, 1)
        )(p32, t32, m_j)
        assert bool(jnp.all(jnp.isfinite(vmap_rae)))

    @pytest.mark.parametrize("offset", [1e5, 1e6])
    def test_rmsd_offset_common_and_independent_mask_grad_vmap(self, offset: float) -> None:
        rng = np.random.default_rng(1644)
        a = _grid_f64(rng.normal(size=(20, 3)))
        b = _grid_f64(rng.normal(size=(20, 3)) + 0.5)
        mask_a = np.ones((20,), dtype=bool)
        mask_b = np.ones((20,), dtype=bool)
        mask_a[0] = False
        mask_b[3] = False
        a_poison = a.copy()
        b_poison = b.copy()
        a_poison[0] = np.nan
        b_poison[3] = 1e30

        with jax.enable_x64(True):
            a64, b64 = jnp.asarray(a, jnp.float64), jnp.asarray(b, jnp.float64)
            ma, mb = jnp.asarray(mask_a), jnp.asarray(mask_b)
            ref_val = np.asarray(rmsd(a64, b64, mask_a=ma, mask_b=mb), dtype=np.float64)
            cond_val = float(
                mixed_condition_number(lambda x, y: rmsd(x, y, mask_a=ma, mask_b=mb), a64, b64)
            )
            ref_g = np.asarray(
                jax.grad(lambda x: rmsd(x, b64, mask_a=ma, mask_b=mb))(a64), dtype=np.float64
            )
            cond_g = float(
                mixed_condition_number(jax.grad(lambda x: rmsd(x, b64, mask_a=ma, mask_b=mb)), a64)
            )

        ma, mb = jnp.asarray(mask_a), jnp.asarray(mask_b)
        for label, shift_a, shift_b in (
            ("common", offset, offset),
            ("independent", offset, 0.0),
        ):
            a32 = jnp.asarray((a_poison + shift_a).astype(np.float32))
            b32 = jnp.asarray((b_poison + shift_b).astype(np.float32))
            assert_forward_error(
                jax.jit(lambda x, y: rmsd(x, y, mask_a=ma, mask_b=mb))(a32, b32),
                ref_val,
                condition=max(cond_val, 1.0),
                what=f"rmsd {label} +{offset}",
            )
            got_g = jax.jit(jax.grad(lambda x, b_ref=b32: rmsd(x, b_ref, mask_a=ma, mask_b=mb)))(
                a32
            )
            assert bool(jnp.all(jnp.isfinite(got_g)))
            assert bool(jnp.all(got_g[0] == 0.0))
            assert bool(jnp.all(got_g[3] == 0.0))
            assert_forward_error(
                got_g, ref_g, condition=max(cond_g, 1.0), what=f"grad(rmsd) {label} +{offset}"
            )
        pw = pairwise_rmsd(
            jnp.stack(
                [
                    jnp.asarray((a_poison + offset).astype(np.float32)),
                    jnp.asarray((b_poison + offset).astype(np.float32)),
                ]
            ),
            jnp.stack([ma, mb]),
        )
        assert_forward_error(pw[0, 1], ref_val, condition=max(cond_val, 1.0), what="pairwise_rmsd")

    @pytest.mark.parametrize("offset", [1e2, 1e4, 1e5, 1e6])
    def test_excess_aurc_offset_jit_and_vmap(self, offset: float) -> None:
        rng = np.random.default_rng(1645)
        conf = _grid_f64(rng.uniform(0.1, 0.9, size=(32,)))
        errs = _grid_f64(rng.uniform(0.0, 2.0, size=(32,)))
        with jax.enable_x64(True):
            ref = np.asarray(
                excess_aurc(jnp.asarray(conf, jnp.float64), jnp.asarray(errs, jnp.float64)),
                dtype=np.float64,
            )
        c32 = jnp.asarray(conf.astype(np.float32))
        e32 = jnp.asarray((errs + offset).astype(np.float32))
        got = jax.jit(excess_aurc)(c32, e32)
        assert_forward_error(got, ref, condition=1.0, what=f"excess_aurc+{offset}")
        batched = jax.vmap(excess_aurc)(jnp.stack([c32, c32]), jnp.stack([e32, e32]))
        assert_forward_error(
            batched,
            np.array([float(ref), float(ref)], dtype=np.float64),
            condition=1.0,
            what=f"vmap(excess_aurc)+{offset}",
        )

    @pytest.mark.parametrize("scale", [1e-30, 1e-20, 1.0, 1e20, 1e30])
    def test_spread_skill_ratio_scale_offset_mask_weights_grad_vmap(self, scale: float) -> None:
        rng = np.random.default_rng(1646)
        pred = _grid_f64(rng.normal(size=(20, 6)))
        target = _grid_f64(rng.normal(size=(20,)) + 0.5)
        mask = np.ones((20,), dtype=bool)
        mask[0] = False
        weights = np.linspace(0.5, 2.5, 20, dtype=np.float64)
        weights[1] = 0.0

        with jax.enable_x64(True):
            p64, t64 = jnp.asarray(pred, jnp.float64), jnp.asarray(target, jnp.float64)
            m_j, w64 = jnp.asarray(mask), jnp.asarray(weights, jnp.float64)
            ref_val = np.asarray(
                spread_skill_ratio(p64, t64, mask=m_j, weights=w64), dtype=np.float64
            )
            cond_val = float(
                mixed_condition_number(
                    lambda a, b: spread_skill_ratio(a, b, mask=m_j, weights=w64), p64, t64
                )
            )
            ref_g = np.asarray(
                jax.grad(lambda a: spread_skill_ratio(a, t64, mask=m_j, weights=w64))(p64),
                dtype=np.float64,
            )
            cond_g = float(
                mixed_condition_number(
                    jax.grad(lambda a: spread_skill_ratio(a, t64, mask=m_j, weights=w64)), p64
                )
            )

        s = np.float32(scale)
        m_j = jnp.asarray(mask)
        w32 = jnp.asarray(weights.astype(np.float32))
        p_arr = (pred * scale).astype(np.float32)
        t_arr = (target * scale).astype(np.float32)
        # Masked row carries a huge finite outlier; zero-weighted row carries NaN.
        p_arr[0, :] = np.float32(1e30)
        t_arr[0] = np.float32(-1e30)
        t_arr[1] = np.float32(np.nan)
        p32 = jnp.asarray(p_arr)
        t32 = jnp.asarray(t_arr)
        got = jax.jit(lambda a, b: spread_skill_ratio(a, b, mask=m_j, weights=w32))(p32, t32)
        assert_forward_error(
            got, ref_val, condition=max(cond_val, 1.0), what=f"spread_skill_ratio@{scale}"
        )
        got_g = jax.jit(jax.grad(lambda a: spread_skill_ratio(a, t32, mask=m_j, weights=w32)))(p32)
        assert bool(jnp.all(jnp.isfinite(got_g)))
        assert bool(jnp.all(got_g[0] == 0.0))
        assert bool(jnp.all(got_g[1] == 0.0))
        assert_forward_error(
            got_g * s,
            ref_g,
            condition=max(cond_g, 1.0),
            what=f"grad(spread_skill_ratio)@{scale}",
        )

        # Offset 1e6 at unit scale + vmap
        if scale == 1.0:
            p_off_arr = (pred + 1e6).astype(np.float32)
            t_off_arr = (target + 1e6).astype(np.float32)
            p_off_arr[0, :] = np.float32(1e30)
            t_off_arr[1] = np.float32(np.nan)
            p_off = jnp.asarray(p_off_arr)
            t_off = jnp.asarray(t_off_arr)
            got_off = jax.jit(lambda a, b: spread_skill_ratio(a, b, mask=m_j, weights=w32))(
                p_off, t_off
            )
            assert_forward_error(
                got_off, ref_val, condition=max(cond_val, 1.0), what="spread_skill_ratio+1e6"
            )
            got_g_off = jax.jit(
                jax.grad(lambda a: spread_skill_ratio(a, t_off, mask=m_j, weights=w32))
            )(p_off)
            assert_forward_error(
                got_g_off, ref_g, condition=max(cond_g, 1.0), what="grad(spread_skill_ratio)+1e6"
            )
            batched = jax.vmap(lambda a, b: spread_skill_ratio(a, b, mask=m_j, weights=w32))(
                jnp.stack([p_off, p32]), jnp.stack([t_off, t32])
            )
            assert_forward_error(
                batched,
                np.array([float(ref_val), float(ref_val)], dtype=np.float64),
                condition=max(cond_val, 1.0),
                what="vmap(spread_skill_ratio)+1e6",
            )

    @pytest.mark.parametrize("offset", [1e4, 1e6])
    def test_sliced_wasserstein_offset_value_grad_and_vmap(self, offset: float) -> None:
        rng = np.random.default_rng(1647)
        x = _grid_f64(rng.normal(size=(24, 3)))
        y = _grid_f64(rng.normal(size=(24, 3)) + 0.5)
        key = jax.random.key(7)
        with jax.enable_x64(True):
            x64, y64 = jnp.asarray(x, jnp.float64), jnp.asarray(y, jnp.float64)
            ref_val = np.asarray(sliced_wasserstein(x64, y64, key=key), dtype=np.float64)
            cond_val = float(
                mixed_condition_number(lambda a, b: sliced_wasserstein(a, b, key=key), x64, y64)
            )
            ref_g = np.asarray(
                jax.grad(lambda a: sliced_wasserstein(a, y64, key=key))(x64), dtype=np.float64
            )
            cond_g = float(
                mixed_condition_number(jax.grad(lambda a: sliced_wasserstein(a, y64, key=key)), x64)
            )
        x32 = jnp.asarray((x + offset).astype(np.float32))
        y32 = jnp.asarray((y + offset).astype(np.float32))
        assert_forward_error(
            jax.jit(lambda a, b: sliced_wasserstein(a, b, key=key))(x32, y32),
            ref_val,
            condition=max(cond_val, 1.0),
            what=f"sliced_wasserstein+{offset}",
        )
        assert_forward_error(
            jax.jit(jax.grad(lambda a: sliced_wasserstein(a, y32, key=key)))(x32),
            ref_g,
            condition=max(cond_g, 1.0),
            what=f"grad(sliced_wasserstein)+{offset}",
        )
        batched = jax.vmap(lambda a, b: sliced_wasserstein(a, b, key=key))(
            jnp.stack([x32, y32]), jnp.stack([y32, x32])
        )
        assert_forward_error(
            batched,
            np.array([float(ref_val), float(ref_val)], dtype=np.float64),
            condition=max(cond_val, 1.0),
            what=f"vmap(sliced_wasserstein)+{offset}",
        )
