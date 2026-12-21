"""Tests for MeanAccumulator, Pebay StreamingMoments, StreamingCovariance, and tree merges."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from jax.sharding import AxisType, PartitionSpec as P
from substrax.testing.accuracy import assert_forward_error

from calibrax.metrics.stateful import (
    covariance_from_batch,
    covariance_summary,
    MeanAccumulator,
    merge_covariance,
    merge_moments,
    moments_from_batch,
    moments_summary,
    StreamingCovariance,
    StreamingMoments,
    tree_merge_covariance,
    tree_merge_moments,
)


def _reference_weighted_moments(x: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
    """Exact float64 reference for weighted M1-M4, variance (ddof=0,1), skewness, kurtosis."""
    x64 = x.astype(np.float64)
    w64 = w.astype(np.float64)
    w_sum = np.sum(w64, axis=0)
    w2_sum = np.sum(w64**2, axis=0)
    mean = np.sum(w64 * x64, axis=0) / w_sum
    diff = x64 - mean[None, ...]
    m2 = np.sum(w64 * diff**2, axis=0)
    m3 = np.sum(w64 * diff**3, axis=0)
    m4 = np.sum(w64 * diff**4, axis=0)
    var0 = m2 / w_sum
    var1 = m2 / (w_sum - w2_sum / w_sum)
    skew = (m3 / w_sum) / (var0**1.5)
    kurt = (m4 / w_sum) / (var0**2) - 3.0
    return {
        "weight": w_sum,
        "effective_sample_size": (w_sum**2) / w2_sum,
        "mean": mean,
        "var0": var0,
        "var1": var1,
        "skewness": skew,
        "excess_kurtosis": kurt,
    }


class TestMeanAccumulator:
    """Device-side weighted batch mean accumulation."""

    def test_weighted_updates_reset_and_zero_record_sanitization(self) -> None:
        acc = MeanAccumulator(["loss", "acc"])
        acc.update({"loss": jnp.asarray(2.0), "acc": jnp.asarray(0.5)}, jnp.asarray(4, jnp.int32))
        acc.update({"loss": jnp.asarray(5.0)}, jnp.asarray(2, jnp.int32))
        # Zero-record batch with NaN must not poison accumulated totals.
        acc.update({"loss": jnp.asarray(jnp.nan)}, jnp.asarray(0, jnp.int32))
        out = acc.compute()
        assert_forward_error(out["loss"], 3.0, condition=1.0, what="MeanAccumulator weighted loss")
        assert_forward_error(out["acc"], 0.5, condition=1.0, what="MeanAccumulator acc")

        acc.reset()
        after = acc.compute()
        assert bool(jnp.isnan(after["loss"]))

    def test_validation_errors(self) -> None:
        acc = MeanAccumulator(["loss"])
        with pytest.raises(KeyError, match="Unknown"):
            acc.update({"other": jnp.asarray(1.0)}, jnp.asarray(1, jnp.int32))
        with pytest.raises(ValueError, match="scalars"):
            acc.update({"loss": jnp.ones((2,))}, jnp.asarray(1, jnp.int32))
        with pytest.raises(TypeError, match="integer"):
            acc.update({"loss": jnp.asarray(1.0)}, jnp.asarray(1.0, jnp.float32))


class TestStreamingMomentsAndCovariance:
    """Weighted Pebay (2016) M1-M4, W2, and C_xy accuracy, associativity, and NNX transforms."""

    def test_streaming_moments_matches_float64_reference_under_offset_and_weights(self) -> None:
        rng = np.random.default_rng(17)
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            x = rng.normal(loc=1000.0, scale=2.5, size=(60, 4)).astype(np.float64)
            w = rng.uniform(0.2, 3.0, size=(60, 1)).astype(np.float64)
            w_full = np.broadcast_to(w, x.shape)
            ref = _reference_weighted_moments(x, w_full)

            mod = StreamingMoments(shape=(4,), dtype=jnp.float64)
            # Feed uneven partitions + an empty-mask chunk under debug_nans(True).
            mod.update(jnp.asarray(x[:13]), weights=jnp.asarray(w[:13, 0]))
            mod.update(jnp.zeros((5, 4), dtype=jnp.float64), mask=jnp.zeros((5,), dtype=jnp.bool_))
            mod.update(jnp.asarray(x[13:37]), weights=jnp.asarray(w[13:37, 0]))
            mod.update(jnp.asarray(x[37:]), weights=jnp.asarray(w[37:, 0]))

        # Verify masked NaN inputs do not poison moments (staged outside debug_nans).
        with jax.enable_x64(True):
            mod.update(
                jnp.full((3, 4), jnp.nan, dtype=jnp.float64),
                mask=jnp.zeros((3,), dtype=jnp.bool_),
            )

        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            s0 = mod.compute(ddof=0)
            s1 = mod.compute(ddof=1)

            mean_kappa = max(
                float(np.linalg.norm(np.sum(w_full * np.abs(x), axis=0) / ref["weight"]))
                / float(np.linalg.norm(ref["mean"])),
                1.0,
            )
            var_kappa = max(
                float(
                    np.linalg.norm(
                        np.sum(w_full * (np.abs(x) + np.abs(ref["mean"])[None, :]), axis=0)
                        / (ref["weight"] * np.sqrt(ref["var0"]))
                    )
                ),
                1.0,
            )
            assert_forward_error(s0["mean"], ref["mean"], condition=mean_kappa, what="Pebay mean")
            assert_forward_error(
                s0["variance"], ref["var0"], condition=var_kappa**2, what="Pebay var ddof=0"
            )
            assert_forward_error(
                s1["variance"], ref["var1"], condition=var_kappa**2, what="Pebay var ddof=1"
            )
            assert_forward_error(
                s0["skewness"], ref["skewness"], condition=var_kappa**3, what="Pebay skewness"
            )
            assert_forward_error(
                s0["excess_kurtosis"],
                ref["excess_kurtosis"],
                condition=var_kappa**4,
                what="Pebay excess_kurtosis",
            )
            assert_forward_error(
                s0["effective_sample_size"],
                ref["effective_sample_size"],
                condition=1.0,
                what="Pebay effective sample size",
            )

    def test_streaming_covariance_matches_float64_reference(self) -> None:
        rng = np.random.default_rng(29)
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            x = rng.normal(loc=50.0, scale=3.0, size=(48, 3)).astype(np.float64)
            y = 1.7 * x + rng.normal(loc=-20.0, scale=1.2, size=(48, 3)).astype(np.float64)
            w = rng.uniform(0.5, 2.5, size=(48,)).astype(np.float64)

            mod = StreamingCovariance(shape=(3,), dtype=jnp.float64)
            mod.update(jnp.asarray(x[:17]), jnp.asarray(y[:17]), weights=jnp.asarray(w[:17]))
            mod.update(jnp.asarray(x[17:]), jnp.asarray(y[17:]), weights=jnp.asarray(w[17:]))
            got = mod.compute(ddof=1)

            w_col = w[:, None]
            w_sum = np.sum(w_col, axis=0)
            w2_sum = np.sum(w_col**2, axis=0)
            mx = np.sum(w_col * x, axis=0) / w_sum
            my = np.sum(w_col * y, axis=0) / w_sum
            dx, dy = x - mx[None, :], y - my[None, :]
            denom1 = w_sum - w2_sum / w_sum
            ref_cov = np.sum(w_col * dx * dy, axis=0) / denom1
            ref_corr = np.sum(w_col * dx * dy, axis=0) / np.sqrt(
                np.sum(w_col * dx**2, axis=0) * np.sum(w_col * dy**2, axis=0)
            )
            cov_kappa = max(
                float(np.linalg.norm(np.sum(w_col * np.abs(x) * np.abs(y), axis=0) / denom1))
                / float(np.linalg.norm(ref_cov)),
                1.0,
            )
            assert_forward_error(
                got["covariance"], ref_cov, condition=cov_kappa, what="Pebay covariance ddof=1"
            )
            assert_forward_error(
                got["correlation"], ref_corr, condition=cov_kappa, what="Pebay correlation"
            )

    def test_tree_merge_and_shard_map_check_vma_match_single_batch(self) -> None:
        rng = np.random.default_rng(7)
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            # Test odd shard count (5) directly via tree_merge_moments and tree_merge_covariance.
            x = jnp.asarray(rng.normal(loc=10.0, scale=2.0, size=(5, 12, 3)), dtype=jnp.float64)
            y = jnp.asarray(2.0 * np.asarray(x) + rng.normal(size=(5, 12, 3)), dtype=jnp.float64)
            per_shard_m = jax.vmap(lambda b: moments_from_batch(b, dtype=jnp.float64))(x)
            merged_m = tree_merge_moments(per_shard_m)
            whole_m = moments_from_batch(x.reshape(60, 3), dtype=jnp.float64)
            assert_forward_error(
                moments_summary(merged_m)["variance"],
                moments_summary(whole_m)["variance"],
                condition=100.0,
                what="5-shard tree_merge_moments variance",
            )

            per_shard_c = jax.vmap(lambda a, b: covariance_from_batch(a, b, dtype=jnp.float64))(
                x, y
            )
            merged_c = tree_merge_covariance(per_shard_c)
            whole_c = covariance_from_batch(x.reshape(60, 3), y.reshape(60, 3), dtype=jnp.float64)
            assert_forward_error(
                covariance_summary(merged_c)["covariance"],
                covariance_summary(whole_c)["covariance"],
                condition=100.0,
                what="5-shard tree_merge_covariance covariance",
            )

            # Verify jax.shard_map(..., out_specs=P("data"), check_vma=True) + tree_merge_moments.
            mesh = jax.make_mesh((len(jax.devices()),), ("data",), axis_types=(AxisType.Auto,))
            n_dev = len(jax.devices())
            x_sharded = jnp.asarray(
                rng.normal(loc=3.0, scale=1.5, size=(n_dev * 8, 2)), dtype=jnp.float64
            )

            def _local_moments(local_x: jax.Array) -> object:
                st = moments_from_batch(local_x, dtype=jnp.float64)
                return jax.tree.map(lambda leaf: leaf[None, ...], st)

            sharded_fn = jax.shard_map(
                _local_moments,
                mesh=mesh,
                in_specs=P("data"),
                out_specs=P("data"),
                check_vma=True,
            )
            per_dev = sharded_fn(x_sharded)
            reduced = tree_merge_moments(per_dev)  # type: ignore[arg-type]
            ref_whole = moments_from_batch(x_sharded, dtype=jnp.float64)
            assert_forward_error(
                moments_summary(reduced)["mean"],
                moments_summary(ref_whole)["mean"],
                condition=10.0,
                what="shard_map tree_merge_moments mean",
            )

    @pytest.mark.parametrize("graph", [True, False])
    def test_nnx_jit_split_merge_and_reset_both_modes(self, graph: bool) -> None:
        mod = StreamingMoments(shape=(2,), dtype=jnp.float32)

        @nnx.jit(graph=graph)
        def step(m: StreamingMoments, batch: jax.Array) -> jax.Array:
            m.update(batch)
            return m.compute()["mean"]

        b1 = jnp.array([[1.0, 3.0], [3.0, 5.0]], dtype=jnp.float32)
        b2 = jnp.array([[5.0, 7.0], [7.0, 9.0]], dtype=jnp.float32)
        if graph:
            m1 = step(mod, b1)
            m2 = step(mod, b2)
            np.testing.assert_array_equal(np.asarray(m1), np.array([2.0, 4.0], dtype=np.float32))
            np.testing.assert_array_equal(np.asarray(m2), np.array([4.0, 6.0], dtype=np.float32))
        else:
            # Tree mode (graph=False) is functional: invoke the jitted step and verify split/merge.
            m_tree = step(mod, b1)
            np.testing.assert_array_equal(
                np.asarray(m_tree), np.array([2.0, 4.0], dtype=np.float32)
            )
            mod.reset()
            gdef, state = nnx.split(mod, graph=False)
            assert str(state) != "State({})"
            rebuilt = nnx.merge(gdef, state)
            rebuilt.update(b1)
            rebuilt.update(b2)
            np.testing.assert_array_equal(
                np.asarray(rebuilt.compute()["mean"]), np.array([4.0, 6.0], dtype=np.float32)
            )
        mod.reset()
        assert float(mod.weight[...][0]) == 0.0
        # Associativity sanity check on direct merge_moments / merge_covariance.
        sa = moments_from_batch(b1)
        sb = moments_from_batch(b2)
        sab = merge_moments(sa, sb)
        np.testing.assert_array_equal(np.asarray(sab.mean), np.array([4.0, 6.0], dtype=np.float32))
        ca = covariance_from_batch(b1, b1 * 2.0)
        cb = covariance_from_batch(b2, b2 * 2.0)
        cab = merge_covariance(ca, cb)
        assert_forward_error(
            covariance_summary(cab)["correlation"][0],
            1.0,
            condition=1.0,
            what="merged covariance correlation",
        )

    def test_large_mean_empty_merge_one_sample_ddof1_and_invalid_weights(self) -> None:
        # Regression 1: merging large-mean state with empty state stays NaN-free under debug_nans.
        with jax.debug_nans(True), jax.numpy_dtype_promotion("strict"):
            big = moments_from_batch(jnp.array([1.0e10, 1.0e10 + 1.0], dtype=jnp.float32))
            empty_m = moments_from_batch(
                jnp.array([0.0], dtype=jnp.float32), mask=jnp.array([False])
            )
            merged_m = merge_moments(big, empty_m)
            assert bool(jnp.isfinite(merged_m.m4))

            big_c = covariance_from_batch(
                jnp.array([1.0e20, 1.0e20], dtype=jnp.float32),
                jnp.array([1.0e20, 1.0e20], dtype=jnp.float32),
            )
            empty_c = covariance_from_batch(
                jnp.array([0.0], dtype=jnp.float32),
                jnp.array([0.0], dtype=jnp.float32),
                mask=jnp.array([False]),
            )
            merged_c = merge_covariance(big_c, empty_c)
            assert bool(jnp.isfinite(merged_c.c_xy))

        # Regression 2: 1-sample ddof=1 returns NaN even when fl(w*w)/w rounds 1 ULP below w.
        one_m32 = moments_from_batch(
            jnp.array([42.0], dtype=jnp.float32), weights=jnp.array([48.588676], dtype=jnp.float32)
        )
        assert bool(jnp.isnan(moments_summary(one_m32, ddof=1)["variance"]))
        one_c32 = covariance_from_batch(
            jnp.array([42.0], dtype=jnp.float32),
            jnp.array([7.0], dtype=jnp.float32),
            weights=jnp.array([48.588676], dtype=jnp.float32),
        )
        assert bool(jnp.isnan(covariance_summary(one_c32, ddof=1)["covariance"]))
        with jax.enable_x64(True):
            one_m64 = moments_from_batch(
                jnp.array([42.0], dtype=jnp.float64),
                weights=jnp.array([26.759022070803898], dtype=jnp.float64),
            )
            assert bool(jnp.isnan(moments_summary(one_m64, ddof=1)["variance"]))

        # Regression 3: negative or NaN unmasked weights propagate NaN instead of silent drop.
        neg_m = moments_from_batch(
            jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32),
            weights=jnp.array([1.0, -5.0, 1.0], dtype=jnp.float32),
        )
        assert bool(jnp.isnan(neg_m.mean))
        nan_c = covariance_from_batch(
            jnp.array([1.0, 2.0], dtype=jnp.float32),
            jnp.array([3.0, 4.0], dtype=jnp.float32),
            weights=jnp.array([1.0, jnp.nan], dtype=jnp.float32),
        )
        assert bool(jnp.isnan(nan_c.c_xy))
