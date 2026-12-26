"""Tests for moving and circular block bootstrap in ``bootstrap_interval``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from calibrax.statistics import bootstrap_interval
from calibrax.statistics.bootstrap import _draw_bootstrap_indices


class TestBlockBootstrap:
    """Contiguous moving/circular block resampling, memory chunking, and AR(1) coverage."""

    def test_block_length_one_is_bit_identical_to_default_iid(self) -> None:
        data = jnp.linspace(-2.0, 3.0, 24, dtype=jnp.float32)
        key = jax.random.key(12)
        iid = bootstrap_interval(jnp.mean, data, key=key, num_resamples=64)
        explicit = bootstrap_interval(
            jnp.mean, data, key=key, num_resamples=64, block_length=1, block_method="circular"
        )
        np.testing.assert_array_equal(np.asarray(iid.samples), np.asarray(explicit.samples))
        assert float(iid.lower) == float(explicit.lower)
        assert float(iid.upper) == float(explicit.upper)

    @pytest.mark.parametrize("block_method", ["circular", "moving"])
    def test_block_index_contiguity_and_boundary_rules(self, block_method: str) -> None:
        length, block_length = 17, 5
        keys = jax.random.split(jax.random.key(5), 32)
        idx_batch = np.asarray(
            jax.vmap(
                lambda k: _draw_bootstrap_indices(
                    k,
                    length,
                    block_length=block_length,
                    block_method=block_method,  # type: ignore[arg-type]
                )
            )(keys)
        )
        assert idx_batch.shape == (32, length)
        assert np.all((idx_batch >= 0) & (idx_batch < length))

        # Every complete or trailing block must increment by +1 (mod length for circular).
        for row in idx_batch:
            for start in range(0, length, block_length):
                block = row[start : min(start + block_length, length)]
                steps = np.diff(block)
                if block_method == "moving":
                    assert np.all(steps == 1)
                else:
                    assert np.all((steps % length) == 1)

        if block_method == "circular":
            # Over 32 draws of 4 blocks, wrap-around across n-1 -> 0 must actually occur.
            wraps = np.any((idx_batch[:, :-1] == length - 1) & (idx_batch[:, 1:] == 0))
            assert bool(wraps)

    @pytest.mark.parametrize("block_method", ["circular", "moving"])
    def test_chunked_batch_size_and_jit_match_unbatched(self, block_method: str) -> None:
        # Use exact integers so batched and unbatched sums match bit-for-bit.
        data_a = jnp.arange(20, dtype=jnp.int32)
        data_b = jnp.arange(20, dtype=jnp.int32) * 2
        key = jax.random.key(77)

        def paired_sum(a: jax.Array, b: jax.Array) -> jax.Array:
            return jnp.sum(a + b)

        unbatched = bootstrap_interval(
            paired_sum,
            data_a,
            data_b,
            key=key,
            num_resamples=40,
            block_length=4,
            block_method=block_method,  # type: ignore[arg-type]
        )
        chunked = bootstrap_interval(
            paired_sum,
            data_a,
            data_b,
            key=key,
            num_resamples=40,
            batch_size=8,
            block_length=4,
            block_method=block_method,  # type: ignore[arg-type]
        )
        jitted = jax.jit(
            lambda x, y, k: bootstrap_interval(
                paired_sum,
                x,
                y,
                key=k,
                num_resamples=40,
                batch_size=8,
                block_length=4,
                block_method=block_method,  # type: ignore[arg-type]
            )
        )(data_a, data_b, key)

        np.testing.assert_array_equal(np.asarray(unbatched.samples), np.asarray(chunked.samples))
        np.testing.assert_array_equal(np.asarray(unbatched.samples), np.asarray(jitted.samples))

    def test_block_bootstrap_captures_ar1_serial_correlation_width(self) -> None:
        rng = np.random.default_rng(2026)
        n = 256
        phi = 0.85
        eps = rng.normal(size=n)
        series = np.empty(n, dtype=np.float64)
        series[0] = eps[0]
        for i in range(1, n):
            series[i] = phi * series[i - 1] + eps[i]

        x = jnp.asarray(series, dtype=jnp.float32)
        key = jax.random.key(3)
        iid_ci = bootstrap_interval(jnp.mean, x, key=key, num_resamples=400, block_length=1)
        blk_ci = bootstrap_interval(
            jnp.mean, x, key=key, num_resamples=400, batch_size=50, block_length=16
        )
        iid_width = float(iid_ci.upper - iid_ci.lower)
        blk_width = float(blk_ci.upper - blk_ci.lower)
        # Positive AR(1) inflates SE(mean) by ~sqrt((1+phi)/(1-phi)) ~= 3.5x; block CI
        # must be substantially wider than naive i.i.d. bootstrap.
        assert blk_width > 2.0 * iid_width

    def test_validation_errors(self) -> None:
        x = jnp.arange(10, dtype=jnp.float32)
        key = jax.random.key(0)
        with pytest.raises(ValueError, match="block_length must be a positive integer >= 1"):
            bootstrap_interval(jnp.mean, x, key=key, block_length=0)
        with pytest.raises(TypeError, match="block_length"):
            bootstrap_interval(jnp.mean, x, key=key, block_length=True)
        with pytest.raises(ValueError, match="must not exceed"):
            bootstrap_interval(jnp.mean, x, key=key, block_length=11)
        with pytest.raises(ValueError, match="block_method"):
            bootstrap_interval(
                jnp.mean,
                x,
                key=key,
                block_length=2,
                block_method="invalid",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="requires block_length=1"):
            bootstrap_interval(jnp.mean, x, key=key, method="bca", block_length=3)
