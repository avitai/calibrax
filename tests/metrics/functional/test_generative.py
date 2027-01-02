"""Tests for the generative domain (Kynkaanniemi et al. 2019 precision/recall,
density-weighted variants, and the tabular privacy checks)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics.functional.generative import (
    closest_record_distances,
    dcr_share,
    density_weighted_precision,
    density_weighted_recall,
    distance_to_closest_record,
    frechet_distance,
    frechet_feature_distance,
    inception_score,
    inception_score_per_split,
    manifold_precision,
    manifold_radii,
    manifold_recall,
    memorization_rate,
)


def _blobs(seed: int, center: tuple[float, float], scale: float, n: int = 100) -> jax.Array:
    rng = np.random.default_rng(seed)
    return jnp.asarray(np.array(center) + scale * rng.standard_normal((n, 2)))


@pytest.fixture
def real() -> jax.Array:
    return jnp.concatenate([_blobs(42, (0.0, 0.0), 0.5, 50), _blobs(43, (4.0, 4.0), 0.5, 50)])


@pytest.fixture
def far() -> jax.Array:
    return _blobs(44, (10.0, 10.0), 0.5)


class TestManifoldRadii:
    def test_unit_grid(self) -> None:
        grid = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        assert bool(jnp.allclose(manifold_radii(grid, k=1), 1.0, rtol=1e-5))
        assert bool(jnp.allclose(manifold_radii(grid, k=2), 1.0, rtol=1e-5))
        assert bool(jnp.allclose(manifold_radii(grid, k=3), jnp.sqrt(2.0), rtol=1e-5))


class TestManifoldPrecisionRecall:
    def test_identical_samples_score_one(self, real: jax.Array) -> None:
        assert manifold_precision(real, real, k=3) == pytest.approx(1.0, abs=1e-6)
        assert manifold_recall(real, real, k=3) == pytest.approx(1.0, abs=1e-6)

    def test_far_samples_score_near_zero(self, real: jax.Array, far: jax.Array) -> None:
        assert float(manifold_precision(real, far, k=3)) < 0.1
        assert float(manifold_recall(real, far, k=3)) < 0.1

    def test_one_covered_mode_has_high_precision_and_partial_recall(self, real: jax.Array) -> None:
        generated = _blobs(45, (0.0, 0.0), 0.7)
        assert float(manifold_precision(real, generated, k=3)) > 0.5
        assert 0.1 < float(manifold_recall(real, generated, k=3)) < 0.9

    def test_rejects_mismatched_feature_dimensions(self) -> None:
        with pytest.raises(ValueError, match="feature dimension"):
            manifold_precision(jnp.ones((5, 2)), jnp.ones((5, 3)))

    @given(seed=st.integers(min_value=0, max_value=200), k=st.integers(min_value=1, max_value=5))
    @settings(max_examples=25, deadline=None)
    def test_values_are_fractions(self, seed: int, k: int) -> None:
        rng = np.random.default_rng(seed)
        real_features = jnp.asarray(rng.standard_normal((12, 3)))
        generated = jnp.asarray(rng.standard_normal((9, 3)))
        for value in (
            manifold_precision(real_features, generated, k=k),
            manifold_recall(real_features, generated, k=k),
            density_weighted_precision(real_features, generated, k=k),
            density_weighted_recall(real_features, generated, k=k),
        ):
            assert 0.0 <= float(value) <= 1.0 + 1e-6


class TestDensityWeighted:
    def test_identical_samples_score_one(self, real: jax.Array) -> None:
        assert density_weighted_precision(real, real, k=5) == pytest.approx(1.0, abs=1e-5)
        assert density_weighted_recall(real, real, k=5) == pytest.approx(1.0, abs=1e-5)

    def test_far_samples_score_near_zero(self, real: jax.Array, far: jax.Array) -> None:
        assert float(density_weighted_precision(real, far, k=5)) < 0.1
        assert float(density_weighted_recall(real, far, k=5)) < 0.1


class TestPrivacy:
    # Hand-derived mixed-type fixture:
    # real: a=[0, 1, 2, 3] (range 3), b=[0, 2, 4, 6] (range 6), categorical c=[0, 1, 2, 3]
    # generated: a=[2, 3, 4, 5], b=[4, 6, 8, 10], categorical c=[0, 1, 0, 0]
    # Per-record closest distances: [1/3, 1/3, 5/9, 2/3], mean = 17/36, exact-match = 0.0.
    MIXED_REAL = jnp.array(
        [[0.0, 0.0, 0.0], [1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [3.0, 6.0, 3.0]],
        dtype=jnp.float32,
    )
    MIXED_GEN = jnp.array(
        [[2.0, 4.0, 0.0], [3.0, 6.0, 1.0], [4.0, 8.0, 0.0], [5.0, 10.0, 0.0]],
        dtype=jnp.float32,
    )
    MIXED_CAT = jnp.array([False, False, True])

    def test_copies_have_zero_distance_and_full_memorization(self, real: jax.Array) -> None:
        assert distance_to_closest_record(real, real) == pytest.approx(0.0, abs=1e-6)
        assert memorization_rate(real, real) == pytest.approx(1.0, abs=1e-6)

    def test_perturbed_records_are_not_memorised(self, real: jax.Array) -> None:
        generated = real + 0.01
        assert memorization_rate(real, generated) == pytest.approx(0.0, abs=1e-6)
        assert float(distance_to_closest_record(real, generated)) > 0.0

    def test_closest_record_distance_is_normalised_and_column_count_invariant(self) -> None:
        # Offset by 0.5 of the real range in every column gives 0.5 regardless of column count.
        real_2 = jnp.array([[0.0, 0.0], [10.0, 100.0]])
        gen_2 = jnp.array([[5.0, 50.0]])
        real_4 = jnp.array([[0.0, 0.0, 0.0, 0.0], [10.0, 100.0, 2.0, 4.0]])
        gen_4 = jnp.array([[5.0, 50.0, 1.0, 2.0]])
        assert distance_to_closest_record(real_2, gen_2) == pytest.approx(0.5, abs=1e-6)
        assert distance_to_closest_record(real_4, gen_4) == pytest.approx(0.5, abs=1e-6)

    def test_mixed_type_hand_derived_fixture(self) -> None:
        expected = np.array([1.0 / 3.0, 1.0 / 3.0, 5.0 / 9.0, 2.0 / 3.0], dtype=np.float64)
        distances = closest_record_distances(
            self.MIXED_REAL, self.MIXED_GEN, categorical=self.MIXED_CAT
        )
        np.testing.assert_allclose(np.asarray(distances, dtype=np.float64), expected, atol=1e-6)
        assert distance_to_closest_record(
            self.MIXED_REAL, self.MIXED_GEN, categorical=self.MIXED_CAT
        ) == pytest.approx(17.0 / 36.0, abs=1e-6)
        assert memorization_rate(
            self.MIXED_REAL, self.MIXED_GEN, categorical=self.MIXED_CAT
        ) == pytest.approx(0.0, abs=1e-6)

    def test_zero_range_column_uses_exact_match(self) -> None:
        # Column 0 is constant 5.0 in reference; matching scores 0, differing scores 1.
        # Column 1 has range 4.0; exact match scores 0.
        real_records = jnp.array([[5.0, 0.0], [5.0, 4.0]])
        generated = jnp.array([[5.0, 0.0], [5.1, 0.0]])
        distances = closest_record_distances(real_records, generated)
        np.testing.assert_allclose(np.asarray(distances), np.array([0.0, 0.5]), atol=1e-6)
        assert memorization_rate(real_records, generated) == pytest.approx(0.5, abs=1e-6)

    def test_partial_memorization(self) -> None:
        real_records = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        generated = jnp.array([[1.0, 2.0], [9.0, 9.0], [3.0, 4.0], [0.0, 0.0]])
        assert memorization_rate(real_records, generated) == pytest.approx(0.5, abs=1e-6)

    def test_memorization_rate_does_not_underflow_small_numeric_gap(self) -> None:
        # |1e-20 - 0.0| / 1e30 underflows to 0.0 in float32, yet no generated row equals
        # any reference row; exact-match must read per-column equality, not d == 0.
        ref = jnp.array([[0.0], [1e30]], dtype=jnp.float32)
        gen = jnp.array([[1e-20]], dtype=jnp.float32)
        assert memorization_rate(ref, gen) == pytest.approx(0.0, abs=1e-6)
        assert memorization_rate(ref, gen, chunk_size=1) == pytest.approx(0.0, abs=1e-6)
        assert float(jax.jit(memorization_rate)(ref, gen)) == pytest.approx(0.0, abs=1e-6)

    def test_missing_values_follow_sdmetrics_rules(self) -> None:
        # One NaN in a reference cell must not poison column ranges or finite rows.
        ref = jnp.array([[0.0, 0.0], [1.0, jnp.nan], [2.0, 2.0]], dtype=jnp.float32)
        gen = jnp.array([[0.0, 0.0], [2.0, 2.0]], dtype=jnp.float32)
        np.testing.assert_allclose(
            np.asarray(closest_record_distances(ref, gen)),
            np.array([0.0, 0.0], dtype=np.float32),
            atol=1e-6,
        )
        assert distance_to_closest_record(ref, gen) == pytest.approx(0.0, abs=1e-6)
        assert memorization_rate(ref, gen) == pytest.approx(1.0, abs=1e-6)

        # Both missing -> 0.0 (and counts as column match); one missing -> 1.0 (not a match).
        ref_nan = jnp.array([[0.0, jnp.nan], [2.0, 2.0]], dtype=jnp.float32)
        gen_nan = jnp.array([[0.0, jnp.nan], [0.0, 1.0], [2.0, jnp.nan]], dtype=jnp.float32)
        np.testing.assert_allclose(
            np.asarray(closest_record_distances(ref_nan, gen_nan)),
            np.array([0.0, 0.5, 0.5], dtype=np.float32),
            atol=1e-6,
        )
        assert memorization_rate(ref_nan, gen_nan) == pytest.approx(1.0 / 3.0, abs=1e-6)

        # All-NaN reference column: both-NaN scores 0, finite vs NaN scores 1.
        ref_all_nan = jnp.array([[0.0, jnp.nan], [2.0, jnp.nan]], dtype=jnp.float32)
        gen_all_nan = jnp.array([[0.0, jnp.nan], [0.0, 5.0]], dtype=jnp.float32)
        np.testing.assert_allclose(
            np.asarray(closest_record_distances(ref_all_nan, gen_all_nan)),
            np.array([0.0, 0.5], dtype=np.float32),
            atol=1e-6,
        )
        assert memorization_rate(ref_all_nan, gen_all_nan) == pytest.approx(0.5, abs=1e-6)

    def test_zero_columns_and_zero_rows_raise_value_error(self) -> None:
        empty_cols = jnp.zeros((4, 0), dtype=jnp.float32)
        empty_rows = jnp.zeros((0, 3), dtype=jnp.float32)
        non_empty = jnp.ones((4, 3), dtype=jnp.float32)
        for fn in (closest_record_distances, distance_to_closest_record, memorization_rate):
            with pytest.raises(ValueError, match="at least one column"):
                fn(empty_cols, empty_cols)
            with pytest.raises(ValueError, match="at least one sample"):
                fn(empty_rows, non_empty)
            with pytest.raises(ValueError, match="at least one sample"):
                fn(non_empty, empty_rows)

    def test_dcr_share_uses_training_ranges_and_half_ties(self) -> None:
        train = jnp.array([[0.0, 0.0], [10.0, 10.0]])
        holdout = jnp.array([[2.0, 2.0], [2.0, 2.0]])
        # When holdout == train, all distances tie -> share is 0.5.
        assert dcr_share(train, train, self.MIXED_REAL[:, :2]) == pytest.approx(0.5, abs=1e-6)
        # Generated copies of train (disjoint from holdout) -> share is 1.0.
        assert dcr_share(train, holdout, train) == pytest.approx(1.0, abs=1e-6)
        # Generated copies of holdout (disjoint from train) -> share is 0.0.
        assert dcr_share(train, holdout, holdout) == pytest.approx(0.0, abs=1e-6)
        # Holdout has zero range (all [2, 2]), so training range (10.0) must scale holdout
        # distances too: gen = [3, 3] is at distance 0.3 from train [0, 0] and 0.1 from
        # holdout [2, 2] under training ranges -> closer to holdout (share 0.0).
        # Under holdout's own zero range it would wrongly score 1.0 from holdout and flip!
        gen_near_holdout = jnp.array([[3.0, 3.0]])
        assert dcr_share(train, holdout, gen_near_holdout) == pytest.approx(0.0, abs=1e-6)

    def test_dcr_share_refuses_unequal_train_and_holdout_sizes(self) -> None:
        """Unequal train/holdout splits bias nearest-neighbor share toward n_train/(n_train+n_holdout)."""
        rng = np.random.default_rng(154)
        train_400 = jnp.asarray(rng.standard_normal((400, 3)), dtype=jnp.float32)
        holdout_100 = jnp.asarray(rng.standard_normal((100, 3)), dtype=jnp.float32)
        holdout_400 = jnp.asarray(rng.standard_normal((400, 3)), dtype=jnp.float32)
        gen_400 = jnp.asarray(rng.standard_normal((400, 3)), dtype=jnp.float32)

        # Unequal 400:100 split previously scored ~0.80 on an i.i.d. un-overfit generator.
        with pytest.raises(ValueError, match=r"400.*100"):
            dcr_share(train_400, holdout_100, gen_400)
        with pytest.raises(ValueError, match=r"100.*400"):
            dcr_share(holdout_100, train_400, gen_400)

        # Equal 400:400 split stays calibrated around 0.5 (SE <= 0.5 / sqrt(400) = 0.025).
        equal_share = float(dcr_share(train_400, holdout_400, gen_400))
        assert abs(equal_share - 0.5) < 4.0 * (0.5 / np.sqrt(400.0))

    def test_chunked_and_jit_match_eager_and_preserve_float64(self) -> None:
        eager_d = closest_record_distances(
            self.MIXED_REAL, self.MIXED_GEN, categorical=self.MIXED_CAT, chunk_size=None
        )
        for chunk_size in (1, 2, 3, 512):
            chunked_d = closest_record_distances(
                self.MIXED_REAL,
                self.MIXED_GEN,
                categorical=self.MIXED_CAT,
                chunk_size=chunk_size,
            )
            np.testing.assert_array_equal(np.asarray(chunked_d), np.asarray(eager_d))

        jit_crd = jax.jit(
            lambda r, g, c: closest_record_distances(r, g, categorical=c, chunk_size=2)
        )(self.MIXED_REAL, self.MIXED_GEN, self.MIXED_CAT)
        np.testing.assert_allclose(np.asarray(jit_crd), np.asarray(eager_d), atol=1e-6)

        jit_dcr = jax.jit(lambda r, g, c: distance_to_closest_record(r, g, categorical=c))(
            self.MIXED_REAL, self.MIXED_GEN, self.MIXED_CAT
        )
        assert float(jit_dcr) == pytest.approx(17.0 / 36.0, abs=1e-6)

        jit_mem = jax.jit(lambda r, g, c: memorization_rate(r, g, categorical=c))(
            self.MIXED_REAL, self.MIXED_GEN, self.MIXED_CAT
        )
        assert float(jit_mem) == pytest.approx(0.0, abs=1e-6)

        train = self.MIXED_REAL
        holdout = self.MIXED_REAL + jnp.array([0.5, 0.5, 0.0])
        eager_share = dcr_share(train, holdout, self.MIXED_GEN, categorical=self.MIXED_CAT)
        jit_share = jax.jit(lambda t, h, g, c: dcr_share(t, h, g, categorical=c))(
            train, holdout, self.MIXED_GEN, self.MIXED_CAT
        )
        assert float(jit_share) == pytest.approx(float(eager_share), abs=1e-6)

        with jax.enable_x64(True):
            real64 = jnp.asarray(np.asarray(self.MIXED_REAL), dtype=jnp.float64)
            gen64 = jnp.asarray(np.asarray(self.MIXED_GEN), dtype=jnp.float64)
            out64 = closest_record_distances(real64, gen64, categorical=self.MIXED_CAT)
            assert out64.dtype == jnp.float64
            np.testing.assert_allclose(
                np.asarray(out64),
                np.array([1.0 / 3.0, 1.0 / 3.0, 5.0 / 9.0, 2.0 / 3.0], dtype=np.float64),
                atol=1e-15,
            )
            # Sub-float32-ULP dyadic offset collapses to zero range if truncated to float32,
            # while remaining exact in float64 (diff = 2**-30, range = 2**-29 -> 0.5).
            step = 2.0**-30
            tiny_ref = jnp.asarray([[1.0, 0.0], [1.0 + 2.0 * step, 2.0]], dtype=jnp.float64)
            tiny_gen = jnp.asarray([[1.0 + step, 1.0]], dtype=jnp.float64)
            assert float(distance_to_closest_record(tiny_ref, tiny_gen)) == pytest.approx(
                0.5, abs=1e-15
            )

        # vmap and grad over tiled and untiled paths (with constant & categorical columns).
        vmapped = jax.jit(
            jax.vmap(lambda r, g: distance_to_closest_record(r, g, categorical=self.MIXED_CAT))
        )(
            jnp.stack([self.MIXED_REAL, self.MIXED_REAL]),
            jnp.stack([self.MIXED_REAL, self.MIXED_GEN]),
        )
        np.testing.assert_allclose(
            np.asarray(vmapped), np.array([0.0, 17.0 / 36.0], dtype=np.float32), atol=1e-6
        )
        const_ref = jnp.array([[5.0, 0.0], [5.0, 4.0]], dtype=jnp.float32)
        const_gen = jnp.array([[5.0, 1.0], [6.0, 3.0]], dtype=jnp.float32)
        for cs in (None, 1):
            grad_ref, grad_gen = jax.grad(
                lambda r, g, c=cs: distance_to_closest_record(r, g, chunk_size=c), argnums=(0, 1)
            )(const_ref, const_gen)
            assert bool(jnp.all(jnp.isfinite(grad_ref)))
            assert bool(jnp.all(jnp.isfinite(grad_gen)))
            assert bool(jnp.any(grad_gen[:, 1] != 0.0))


class TestFrechetDistance:
    """Tests for frechet_distance and frechet_feature_distance."""

    def test_identical_gaussians_are_zero(self) -> None:
        mean = jnp.array([1.0, -2.0])
        cov = jnp.array([[2.0, 0.3], [0.3, 1.0]])
        assert frechet_distance(mean, cov, mean, cov) == pytest.approx(0.0, abs=1e-5)

    def test_diagonal_closed_form(self) -> None:
        # For diagonal covariances the trace term is sum (sqrt s1 - sqrt s2)^2.
        mean_a, mean_b = jnp.array([0.0, 0.0]), jnp.array([1.0, 2.0])
        cov_a, cov_b = jnp.diag(jnp.array([1.0, 4.0])), jnp.diag(jnp.array([4.0, 1.0]))
        expected = (1.0 + 4.0) + ((1.0 - 2.0) ** 2 + (2.0 - 1.0) ** 2)
        assert frechet_distance(mean_a, cov_a, mean_b, cov_b) == pytest.approx(expected, abs=1e-4)

    def test_symmetric(self) -> None:
        rng = np.random.default_rng(3)
        a = jnp.asarray(rng.standard_normal((50, 3)))
        b = jnp.asarray(rng.standard_normal((60, 3)) + 1.0)
        assert frechet_feature_distance(a, b) == pytest.approx(
            float(frechet_feature_distance(b, a)), abs=1e-4
        )

    def test_feature_distance_matches_statistics(self) -> None:
        rng = np.random.default_rng(4)
        a = jnp.asarray(rng.standard_normal((80, 4)))
        b = jnp.asarray(2.0 * rng.standard_normal((70, 4)) + 0.5)
        expected = frechet_distance(
            jnp.mean(a, axis=0),
            jnp.cov(a, rowvar=False),
            jnp.mean(b, axis=0),
            jnp.cov(b, rowvar=False),
        )
        assert frechet_feature_distance(a, b) == pytest.approx(float(expected), abs=1e-4)
        assert float(frechet_feature_distance(a, b)) > 0.0

    def test_mismatched_features_raise(self) -> None:
        with pytest.raises(ValueError, match="feature dimension"):
            frechet_feature_distance(jnp.ones((5, 2)), jnp.ones((5, 3)))

    @pytest.mark.parametrize(("n_real", "n_generated"), [(1, 5), (5, 1), (1, 1)])
    def test_fewer_than_two_samples_raise(self, n_real: int, n_generated: int) -> None:
        # One sample has no covariance; the distance would otherwise come back as NaN.
        with pytest.raises(ValueError, match="at least two samples"):
            frechet_feature_distance(jnp.ones((n_real, 3)), jnp.ones((n_generated, 3)))

    def test_feature_distance_transforms_and_float64_accuracy(self) -> None:
        """Values and gradients match float64 under jit, vmap, scan, checkpoint, and grad(jit)."""
        rng = np.random.default_rng(169)
        real_np = rng.standard_normal((32, 8)).astype(np.float32)
        gen_np = (1.3 * rng.standard_normal((32, 8)) + 0.4).astype(np.float32)

        with jax.enable_x64(True):
            real64 = jnp.asarray(real_np, dtype=jnp.float64)
            gen64 = jnp.asarray(gen_np, dtype=jnp.float64)
            ref_val = np.asarray(frechet_feature_distance(real64, gen64), dtype=np.float64)
            cond_val = float(mixed_condition_number(frechet_feature_distance, real64, gen64))
            ref_grad = np.asarray(
                jax.grad(frechet_feature_distance, argnums=0)(real64, gen64), dtype=np.float64
            )
            cond_grad = float(
                mixed_condition_number(jax.grad(frechet_feature_distance, argnums=0), real64, gen64)
            )

        real32 = jnp.asarray(real_np, dtype=jnp.float32)
        gen32 = jnp.asarray(gen_np, dtype=jnp.float32)

        assert_forward_error(
            jax.jit(frechet_feature_distance)(real32, gen32),
            ref_val,
            condition=cond_val,
            what="jit(frechet_feature_distance)",
        )
        vmap_vals = jax.jit(jax.vmap(frechet_feature_distance))(
            jnp.stack([real32, gen32]), jnp.stack([gen32, real32])
        )
        assert_forward_error(
            vmap_vals[0], ref_val, condition=cond_val, what="vmap(frechet_feature_distance)[0]"
        )
        assert_forward_error(
            vmap_vals[1], ref_val, condition=cond_val, what="vmap(frechet_feature_distance)[1]"
        )
        _, scan_vals = jax.jit(
            lambda xs: jax.lax.scan(
                lambda carry, pair: (carry, frechet_feature_distance(pair[0], pair[1])),
                jnp.zeros((), dtype=jnp.float32),
                xs,
            )
        )((jnp.stack([real32, gen32]), jnp.stack([gen32, real32])))
        assert_forward_error(
            scan_vals[0], ref_val, condition=cond_val, what="scan(frechet_feature_distance)"
        )

        for label, grad_fn in (
            ("grad", jax.grad(frechet_feature_distance, argnums=0)),
            ("grad(jit)", jax.grad(jax.jit(frechet_feature_distance), argnums=0)),
            ("grad(checkpoint)", jax.grad(jax.checkpoint(frechet_feature_distance), argnums=0)),
        ):
            assert_forward_error(
                grad_fn(real32, gen32),
                ref_grad,
                condition=cond_grad,
                what=f"{label}(frechet_feature_distance)",
            )

    def test_feature_distance_cuda_export_omits_gesvdj(self) -> None:
        """CUDA StableHLO export of value and gradient avoids cuSOLVER ``gesvdj``."""
        spec = jax.ShapeDtypeStruct((32, 8), jnp.float32)
        val_mlir = "\n".join(
            line
            for line in jax.export.export(jax.jit(frechet_feature_distance), platforms=("cuda",))(
                spec, spec
            )
            .mlir_module()
            .splitlines()
            if not line.lstrip().startswith("#loc")
        )
        grad_mlir = "\n".join(
            line
            for line in jax.export.export(
                jax.jit(jax.grad(frechet_feature_distance, argnums=0)), platforms=("cuda",)
            )(spec, spec)
            .mlir_module()
            .splitlines()
            if not line.lstrip().startswith("#loc")
        )
        assert "gesvdj" not in val_mlir
        assert "gesvdj" not in grad_mlir

    def test_frechet_distance_preserves_float64_and_keeps_float32_under_x64(self) -> None:
        """``frechet_distance`` keeps float64 precision and stays float32 on float32/int32."""
        with jax.enable_x64(True):
            mean_a = jnp.array([0.3, -1.7, 0.9], dtype=jnp.float64)
            mean_b = jnp.array([1.1, 0.4, -0.5], dtype=jnp.float64)
            diag_a = jnp.array([1.3, 4.7, 9.2], dtype=jnp.float64)
            diag_b = jnp.array([3.8, 1.9, 5.4], dtype=jnp.float64)
            cov_a = jnp.diag(diag_a)
            cov_b = jnp.diag(diag_b)
            expected = np.float64(
                np.sum((np.asarray(mean_a) - np.asarray(mean_b)) ** 2)
                + np.sum((np.sqrt(np.asarray(diag_a)) - np.sqrt(np.asarray(diag_b))) ** 2)
            )

            got = frechet_distance(mean_a, cov_a, mean_b, cov_b)
            assert got.dtype == jnp.float64
            cond = mixed_condition_number(frechet_distance, mean_a, cov_a, mean_b, cov_b)
            assert_forward_error(
                got, expected, condition=cond, what="frechet_distance float64 diagonal"
            )
            assert (
                frechet_distance(
                    mean_a.astype(jnp.float32),
                    cov_a.astype(jnp.float32),
                    mean_b.astype(jnp.float32),
                    cov_b.astype(jnp.float32),
                ).dtype
                == jnp.float32
            )
            assert (
                frechet_distance(
                    jnp.zeros(2, dtype=jnp.int32),
                    jnp.eye(2, dtype=jnp.int32),
                    jnp.ones(2, dtype=jnp.int32),
                    jnp.eye(2, dtype=jnp.int32),
                ).dtype
                == jnp.float32
            )
            assert (
                frechet_distance(
                    jnp.zeros(2, dtype=jnp.int64),
                    jnp.eye(2, dtype=jnp.int64),
                    jnp.ones(2, dtype=jnp.int64),
                    jnp.eye(2, dtype=jnp.int64),
                ).dtype
                == jnp.float32
            )


class TestInceptionScore:
    """Tests for inception_score and inception_score_per_split."""

    def test_uniform_predictions_score_one(self) -> None:
        probabilities = jnp.full((20, 5), 0.2)
        assert inception_score(probabilities, splits=4) == pytest.approx(1.0, abs=1e-5)

    def test_confident_distinct_classes_score_the_class_count(self) -> None:
        probabilities = jnp.tile(jnp.eye(4), (5, 1))  # 20 one-hot rows over 4 classes
        assert inception_score(probabilities, splits=1) == pytest.approx(4.0, rel=1e-4)

    def test_per_split_has_one_score_per_split(self) -> None:
        probabilities = jnp.tile(jnp.eye(4), (5, 1))
        scores = inception_score_per_split(probabilities, splits=5)
        assert scores.shape == (5,)
        assert float(jnp.std(scores)) == pytest.approx(0.0, abs=1e-5)

    def test_invalid_splits_raise(self) -> None:
        probabilities = jnp.full((4, 3), 1 / 3)
        with pytest.raises(ValueError, match="splits must be"):
            inception_score(probabilities, splits=0)
        with pytest.raises(ValueError, match="splits must be between 1"):
            inception_score(probabilities, splits=5)
