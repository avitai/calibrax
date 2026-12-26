"""The percentile bootstrap interval, checked against scipy.stats.bootstrap as the reference."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from scipy import special, stats
from substrax.testing import TraceCounter
from substrax.testing.accuracy import assert_forward_error

from calibrax.statistics import (
    bootstrap_interval,
    bootstrap_p_value,
    bootstrap_p_value_from_interval,
    BootstrapInterval,
)


def _mean(x: jax.Array) -> jax.Array:
    return jnp.mean(x)


def test_the_interval_matches_scipys_percentile_bootstrap() -> None:
    data = np.random.default_rng(0).normal(3.0, 2.0, size=200)

    ours = bootstrap_interval(_mean, data, key=jax.random.key(0), num_resamples=9999)
    reference = stats.bootstrap(
        (data,), np.mean, n_resamples=9999, method="percentile", rng=np.random.default_rng(1)
    ).confidence_interval

    # Two Monte Carlo estimates of the same interval: the endpoints agree to a fraction of the
    # interval's width (about 0.55 here).
    width = reference.high - reference.low
    assert float(ours.lower) == pytest.approx(reference.low, abs=0.05 * width)
    assert float(ours.upper) == pytest.approx(reference.high, abs=0.05 * width)
    assert float(ours.value) == pytest.approx(float(np.mean(data)), rel=1e-6)


def test_paired_arrays_are_resampled_with_the_same_indices() -> None:
    x = jnp.arange(50.0)

    result = bootstrap_interval(
        lambda a, b: jnp.max(jnp.abs(a - b)), x, x, key=jax.random.key(0), num_resamples=64
    )

    assert float(jnp.max(result.samples)) == 0.0


def test_the_samples_hold_one_value_per_resample() -> None:
    result = bootstrap_interval(_mean, jnp.arange(10.0), key=jax.random.key(0), num_resamples=17)

    assert isinstance(result, BootstrapInterval)
    assert result.samples.shape == (17,)
    assert float(result.lower) <= float(result.value) <= float(result.upper)


def test_the_same_key_reproduces_and_another_key_differs() -> None:
    data = jnp.linspace(0.0, 1.0, 40)

    first = bootstrap_interval(_mean, data, key=jax.random.key(3), num_resamples=100)
    again = bootstrap_interval(_mean, data, key=jax.random.key(3), num_resamples=100)
    other = bootstrap_interval(_mean, data, key=jax.random.key(4), num_resamples=100)

    np.testing.assert_array_equal(np.asarray(first.samples), np.asarray(again.samples))
    assert not np.array_equal(np.asarray(first.samples), np.asarray(other.samples))


def test_rngs_is_refused_in_favor_of_explicit_key() -> None:
    data = jnp.linspace(0.0, 1.0, 40)

    with pytest.raises(TypeError, match="key"):
        bootstrap_interval(_mean, data, key=nnx.Rngs(sample=5), num_resamples=50)  # type: ignore[arg-type]


def test_a_key_is_required() -> None:
    with pytest.raises(TypeError):
        bootstrap_interval(_mean, jnp.ones(3), key=None, num_resamples=10)  # type: ignore[arg-type]


@pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5])
def test_a_confidence_outside_zero_to_one_is_refused(confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_interval(_mean, jnp.ones(3), key=jax.random.key(0), confidence=confidence)


def test_arrays_of_different_lengths_are_refused() -> None:
    with pytest.raises(ValueError, match="same length"):
        bootstrap_interval(
            lambda a, b: jnp.mean(a - b), jnp.ones(3), jnp.ones(4), key=jax.random.key(0)
        )


def test_no_data_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one array"):
        bootstrap_interval(_mean, key=jax.random.key(0))


def test_a_single_observation_gives_a_point_interval() -> None:
    result = bootstrap_interval(_mean, jnp.array([7.0]), key=jax.random.key(0), num_resamples=20)

    assert float(result.lower) == float(result.upper) == float(result.value) == 7.0


def test_jit_traces_once_for_new_data_and_keys() -> None:
    counter = TraceCounter()
    counted_mean = counter.wrap(_mean)
    compiled = jax.jit(
        lambda data, key: bootstrap_interval(counted_mean, data, key=key, num_resamples=32)
    )
    with counter.expect(new_traces=2):  # the point estimate and the vmapped resample
        compiled(jnp.arange(8.0), jax.random.key(0))
    with counter.expect(new_traces=0):
        compiled(jnp.arange(8.0) * 2.0, jax.random.key(1))


@pytest.mark.parametrize(
    ("batch_size", "traces"),
    [
        (None, 2),  # the point estimate and the vmapped resample
        (8, 2),  # the point estimate and one group, which `jax.lax.map` traces once
        (7, 3),  # 32 resamples leave a remainder of 4, which `jax.lax.map` traces separately
    ],
)
def test_a_bootstrap_traces_once_under_jit_and_matches_eager(
    batch_size: int | None, traces: int
) -> None:
    """Each path compiles once, and the compiled program computes what eager execution does.

    Grouping adds no trace per group or per call: the group body traces once (and the remainder
    once more), and new data or a new key reuse the compiled program. The data are small
    integers, so every sum is exact in any order of accumulation: jit and eager compile
    different programs, and on float data their reductions differ in the last bits by backend
    and grouping (on GPU even with no remainder), which says nothing about the draw.
    """
    counter = TraceCounter()
    counted_mean = counter.wrap(_mean)
    compiled = jax.jit(
        lambda data, key: bootstrap_interval(
            counted_mean, data, key=key, num_resamples=32, batch_size=batch_size
        )
    )
    data = jnp.asarray(np.random.default_rng(0).integers(0, 10, size=400).astype(np.float32))

    with counter.expect(new_traces=traces):
        jitted = compiled(data, jax.random.key(0))
    with counter.expect(new_traces=0):
        compiled(data * 2.0, jax.random.key(1))

    eager = bootstrap_interval(
        _mean, data, key=jax.random.key(0), num_resamples=32, batch_size=batch_size
    )
    assert jnp.array_equal(jitted.samples, eager.samples)
    assert float(jitted.value) == float(eager.value)


@pytest.mark.parametrize("batch_size", [None, 1, 3, 7, 32, 1000])
def test_every_batch_size_draws_the_same_resamples(batch_size: int | None) -> None:
    """A resample's indices depend only on its own key, never on how resamples are grouped.

    The statistic sums integers, which is exact in any order, so any difference is the draw.
    """
    data = jnp.arange(1000, dtype=jnp.int32)
    shared = {"key": jax.random.key(11), "num_resamples": 32}

    reference = bootstrap_interval(jnp.sum, data, **shared).samples
    grouped = bootstrap_interval(jnp.sum, data, **shared, batch_size=batch_size).samples

    assert jnp.array_equal(grouped, reference)


def test_a_batched_bootstraps_memory_does_not_grow_with_the_resample_count() -> None:
    """With `batch_size`, ten times the resamples costs less than one resample's indices more.

    XLA's own accounting of the compiled program's temporary buffers, so it reads the same on any
    machine. Drawing every resample's indices up front makes this grow by about four index
    vectors per extra resample; drawing each from its own key inside the group grows only by the
    keys and the per-resample results.
    """
    length = 100_000
    data = jax.ShapeDtypeStruct((length,), jnp.float32)
    key = jax.eval_shape(lambda: jax.random.key(0))

    def temporary_bytes(num_resamples: int) -> int:
        def samples(x: jax.Array, k: jax.Array) -> jax.Array:
            interval = bootstrap_interval(
                _mean, x, key=k, num_resamples=num_resamples, batch_size=10
            )
            return interval.samples

        analysis = jax.jit(samples).lower(data, key).compile().memory_analysis()
        assert analysis is not None, "this backend gives no compiled memory analysis to measure"
        return analysis.temp_size_in_bytes

    one_index_vector = length * jnp.dtype(jnp.int32).itemsize

    assert temporary_bytes(1000) - temporary_bytes(100) < one_index_vector


def _spread(a: jax.Array, b: jax.Array) -> jax.Array:
    """A paired statistic with a reduction in it, so batching could plausibly shift a bit."""
    centred = a - jnp.mean(a)
    return jnp.sum(centred * (b - jnp.mean(b))) / jnp.sqrt(jnp.sum(centred**2) + 1e-12)


#: How far a grouped resample may sit from the ungrouped one, in ULP at the samples' scale.
#: Derived from measurement rather than fitted to a failure: at 32 resamples over 400 to 50,000
#: rows, on CPU and on an RTX 4090, the mean-centred dot product below moved at most 3 ULP and
#: a mean at most 1.6, so this sits a little over twice the worst observed. It is a *rounding*
#: bound -- the grouping changes the order a
#: reduction accumulates in, nothing else -- and a batch that reordered or dropped a resample
#: would exceed it by orders of magnitude.
_GROUPING_ULP_BOUND = 8


@pytest.mark.parametrize("batch_size", [1, 3, 7, 32])
def test_batching_the_resamples_stays_within_rounding(batch_size: int) -> None:
    """`batch_size` bounds memory, and what it costs is a few ULP -- measured, not assumed.

    Each resample's mathematical value is independent of the grouping, but XLA's reduction
    layout is not: a statistic that reduces over the data axis accumulates in an order that
    depends on the batch shape. So this asserts a rounding bound rather than equality: Spearman
    is exact at 100 resamples over 50,000 rows, but the statistic below is not exact at 400, so
    exactness is a per-case measurement.
    """
    data = np.random.default_rng(3).normal(size=400).astype(np.float32)
    other = (data * 0.5 + np.random.default_rng(4).normal(size=400)).astype(np.float32)
    shared = {"key": jax.random.key(11), "num_resamples": 32}

    reference = bootstrap_interval(_spread, data, other, **shared)
    batched = bootstrap_interval(_spread, data, other, **shared, batch_size=batch_size)

    scale = np.float32(np.max(np.abs(np.asarray(reference.samples))))
    allowed = _GROUPING_ULP_BOUND * float(np.spacing(scale))
    worst = float(np.max(np.abs(np.asarray(reference.samples) - np.asarray(batched.samples))))

    assert worst <= allowed, f"grouped resamples moved {worst}, above {allowed}"
    assert float(batched.value) == float(reference.value), "the point estimate is not resampled"


def test_the_rounding_bound_could_have_failed() -> None:
    """A positive control: a different key moves the samples far beyond the bound above."""
    data = np.random.default_rng(3).normal(size=400).astype(np.float32)

    one = bootstrap_interval(_mean, data, key=jax.random.key(11), num_resamples=32)
    other = bootstrap_interval(_mean, data, key=jax.random.key(12), num_resamples=32, batch_size=4)

    scale = np.float32(np.max(np.abs(np.asarray(one.samples))))
    worst = float(np.max(np.abs(np.asarray(one.samples) - np.asarray(other.samples))))

    assert worst > _GROUPING_ULP_BOUND * float(np.spacing(scale))


def test_a_batch_size_above_the_resample_count_is_exact() -> None:
    """The one grouping measured exact for every statistic tried, and why.

    Above `num_resamples` there is a single group and no scan, so the computation is the
    default's shape reached by another route. It therefore saves no memory either, which is
    worth knowing before reaching for it as a safe default.
    """
    data = np.random.default_rng(5).normal(size=50).astype(np.float32)
    other = (data * 0.5).astype(np.float32)
    shared = {"key": jax.random.key(1), "num_resamples": 8}

    for statistic in (_mean, _spread):
        arrays = (data,) if statistic is _mean else (data, other)
        assert jnp.array_equal(
            bootstrap_interval(statistic, *arrays, **shared, batch_size=1000).samples,
            bootstrap_interval(statistic, *arrays, **shared).samples,
        )


@pytest.mark.parametrize("num_resamples", [0, -1])
def test_a_resample_count_below_one_is_refused(num_resamples: int) -> None:
    """No resample would leave no distribution to take an interval from."""
    with pytest.raises(ValueError, match="num_resamples must be a positive integer >= 1"):
        bootstrap_interval(
            _mean, jnp.arange(8.0), key=jax.random.key(0), num_resamples=num_resamples
        )


@pytest.mark.parametrize("batch_size", [0, -1])
def test_a_batch_size_below_one_is_refused(batch_size: int) -> None:
    """Zero would divide the resamples into no groups and evaluate nothing."""
    with pytest.raises(ValueError, match="batch_size must be a positive integer >= 1"):
        bootstrap_interval(_mean, jnp.arange(8.0), key=jax.random.key(0), batch_size=batch_size)


@pytest.mark.parametrize("bad_value", [True, 2.5])
def test_non_integer_and_bool_bootstrap_counts_raise_type_error(bad_value: object) -> None:
    """Booleans and floats are refused with TypeError by shared substrax integer validators."""
    data = jnp.arange(8.0)
    key = jax.random.key(0)
    with pytest.raises(TypeError, match="batch_size"):
        bootstrap_interval(_mean, data, key=key, num_resamples=16, batch_size=bad_value)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="num_resamples"):
        bootstrap_interval(_mean, data, key=key, num_resamples=bad_value)  # type: ignore[arg-type]


def test_numpy_and_jax_int_batch_size_and_chunked_grad_match_unbatched() -> None:
    """PEP 357 integer batch_size works under jit and chunked bootstrap_interval differentiates."""
    data = jnp.linspace(0.0, 1.0, 16, dtype=jnp.float32)
    key = jax.random.key(5)
    expected = bootstrap_interval(_mean, data, key=key, num_resamples=32, batch_size=8)

    for scalar_bs in (np.int64(8), jnp.int32(8)):
        eager = bootstrap_interval(_mean, data, key=key, num_resamples=32, batch_size=scalar_bs)  # type: ignore[arg-type]
        compiled = jax.jit(
            lambda x, k, bs=scalar_bs: bootstrap_interval(
                _mean,
                x,
                key=k,
                num_resamples=32,
                batch_size=bs,  # type: ignore[arg-type]
            )
        )(data, key)
        assert bool(jnp.array_equal(eager.samples, expected.samples))
        assert bool(jnp.array_equal(compiled.samples, expected.samples))

    def _grad_lower(m: Literal["percentile", "bca"], bs: int | None) -> jax.Array:
        return jax.grad(
            lambda x: (
                bootstrap_interval(
                    _mean, x, key=key, num_resamples=32, batch_size=bs, method=m
                ).lower
            )
        )(data)

    methods: tuple[Literal["percentile", "bca"], ...] = ("percentile", "bca")
    for method in methods:
        grad_full = _grad_lower(method, None)
        grad_chunked = _grad_lower(method, 8)
        assert bool(jnp.all(jnp.isfinite(grad_chunked)))
        assert bool(jnp.allclose(grad_chunked, grad_full, rtol=1e-5, atol=1e-6))


def _efron_bca_reference_f64(
    data: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    theta_boot: np.ndarray,
    confidence: float,
) -> tuple[float, float]:
    """Float64 textbook Efron & Tibshirani (1993, sec. 14.3) BCa bounds on fixed resamples."""
    theta_hat = stat_fn(data)
    b_count = theta_boot.size
    pct = (np.count_nonzero(theta_boot < theta_hat) + np.count_nonzero(theta_boot <= theta_hat)) / (
        2.0 * b_count
    )
    z0 = float(special.ndtri(pct))
    n = data.shape[0]
    jack = np.array([stat_fn(np.delete(data, i)) for i in range(n)], dtype=np.float64)
    u = (n - 1) * (np.mean(jack) - jack)
    a_hat = float(np.sum(u**3) / (6.0 * np.sum(u**2) ** 1.5))
    z_alpha = float(special.ndtri((1.0 - confidence) / 2.0))
    num1, num2 = z0 + z_alpha, z0 - z_alpha
    a1 = float(special.ndtr(z0 + num1 / (1.0 - a_hat * num1)))
    a2 = float(special.ndtr(z0 + num2 / (1.0 - a_hat * num2)))
    return float(np.percentile(theta_boot, 100.0 * a1)), float(
        np.percentile(theta_boot, 100.0 * a2)
    )


def test_bca_matches_scipy_bca_interval_on_skewed_lognormal_and_paired_samples() -> None:
    """BCa adjusts for bias and skewness, matching Efron's equations and scipy.stats.bootstrap."""
    rng = np.random.default_rng(17)
    skewed = rng.lognormal(mean=0.0, sigma=1.1, size=80).astype(np.float32)

    for stat_jax, stat_np in (
        (_mean, lambda x: float(np.mean(x))),
        (jnp.var, lambda x: float(np.var(x))),
    ):
        ours = bootstrap_interval(
            stat_jax,
            skewed,
            key=jax.random.key(29),
            num_resamples=2000,
            confidence=0.95,
            method="bca",
        )
        expected_lo, expected_hi = _efron_bca_reference_f64(
            skewed.astype(np.float64),
            stat_np,
            np.asarray(ours.samples, dtype=np.float64),
            0.95,
        )
        width = expected_hi - expected_lo
        assert float(ours.lower) == pytest.approx(expected_lo, abs=2e-3 * width + 1e-5)
        assert float(ours.upper) == pytest.approx(expected_hi, abs=2e-3 * width + 1e-5)

    # End-to-end Monte Carlo comparison against public scipy.stats.bootstrap(..., method="BCa").
    ours_mc = bootstrap_interval(
        _mean, skewed, key=jax.random.key(7), num_resamples=9999, confidence=0.95, method="bca"
    )
    scipy_mc = stats.bootstrap(
        (skewed.astype(np.float64),),
        np.mean,
        n_resamples=9999,
        confidence_level=0.95,
        method="BCa",
        rng=np.random.default_rng(7),
    ).confidence_interval
    mc_width = scipy_mc.high - scipy_mc.low
    assert float(ours_mc.lower) == pytest.approx(scipy_mc.low, abs=0.06 * mc_width)
    assert float(ours_mc.upper) == pytest.approx(scipy_mc.high, abs=0.06 * mc_width)

    # Paired BCa bootstrap parity.
    y_paired = (0.7 * skewed + rng.normal(scale=0.3, size=80)).astype(np.float32)
    ours_paired = bootstrap_interval(
        lambda a, b: jnp.mean(a - b),
        skewed,
        y_paired,
        key=jax.random.key(13),
        num_resamples=4000,
        method="bca",
    )
    scipy_paired = stats.bootstrap(
        (skewed.astype(np.float64), y_paired.astype(np.float64)),
        lambda a, b, axis=-1: np.mean(a - b, axis=axis),
        paired=True,
        n_resamples=4000,
        method="BCa",
        rng=np.random.default_rng(13),
    ).confidence_interval
    p_width = scipy_paired.high - scipy_paired.low
    assert float(ours_paired.lower) == pytest.approx(scipy_paired.low, abs=0.06 * p_width)
    assert float(ours_paired.upper) == pytest.approx(scipy_paired.high, abs=0.06 * p_width)


def test_bca_jit_traces_once_batches_cleanly_and_handles_degenerate_inputs() -> None:
    """BCa compiles under jax.jit without Python int()/if on traced quantiles."""
    counter = TraceCounter()
    counted_mean = counter.wrap(_mean)
    compiled = jax.jit(
        bootstrap_interval,
        static_argnames=("statistic", "num_resamples", "confidence", "batch_size", "method"),
    )
    data = jnp.asarray(np.random.default_rng(2).lognormal(0.0, 0.8, size=32).astype(np.float32))
    # Point estimate + vmapped resamples + vmapped jackknife = 3 traces on initial compilation.
    with counter.expect(new_traces=3):
        first = compiled(
            counted_mean,
            data,
            key=jax.random.key(0),
            num_resamples=64,
            confidence=0.90,
            batch_size=None,
            method="bca",
        )
    with counter.expect(new_traces=0):
        second = compiled(
            counted_mean,
            data * 1.5,
            key=jax.random.key(1),
            num_resamples=64,
            confidence=0.90,
            batch_size=None,
            method="bca",
        )
    assert np.isfinite(float(first.lower))
    assert np.isfinite(float(first.upper))
    assert float(second.lower) == pytest.approx(
        1.5
        * float(
            compiled(
                counted_mean,
                data,
                key=jax.random.key(1),
                num_resamples=64,
                confidence=0.90,
                batch_size=None,
                method="bca",
            ).lower
        ),
        rel=1e-5,
    )

    # Batched BCa matches unbatched BCa within rounding.
    batched = bootstrap_interval(
        _mean,
        data,
        key=jax.random.key(0),
        num_resamples=64,
        confidence=0.90,
        batch_size=8,
        method="bca",
    )
    assert float(batched.lower) == pytest.approx(float(first.lower), rel=1e-5)
    assert float(batched.upper) == pytest.approx(float(first.upper), rel=1e-5)

    # Constant sample has zero jackknife variance -> returns (NaN, NaN) without warning, matching SciPy.
    const_bca = bootstrap_interval(
        _mean,
        jnp.full(8, 3.0, dtype=jnp.float32),
        key=jax.random.key(0),
        num_resamples=32,
        method="bca",
    )
    assert np.isnan(float(const_bca.lower))
    assert np.isnan(float(const_bca.upper))

    with pytest.raises(ValueError, match="at least 2"):
        bootstrap_interval(_mean, jnp.array([1.0]), key=jax.random.key(0), method="bca")
    with pytest.raises(ValueError, match="method"):
        bootstrap_interval(_mean, data, key=jax.random.key(0), method="unknown")  # type: ignore[arg-type]


def test_bootstrap_p_value_inverts_bca_and_percentile_intervals_and_jits() -> None:
    """BCa p-value inversion agrees with BCa CI inclusion and supports vector thresholds + JIT."""
    rng = np.random.default_rng(41)
    skewed = rng.lognormal(mean=0.0, sigma=1.0, size=60).astype(np.float32)
    key = jax.random.key(19)

    interval = bootstrap_interval(
        _mean, skewed, key=key, num_resamples=2000, confidence=0.90, method="bca"
    )
    # Exact CI duality at alpha = 0.05 (two-sided 90% CI -> 5% each tail):
    # null slightly below lower bound -> p_greater < 0.05; slightly above -> p_greater > 0.05.
    lo = float(interval.lower)
    hi = float(interval.upper)
    eps = 0.02 * (hi - lo)
    p_below_lo, p_above_lo = bootstrap_p_value(
        _mean,
        skewed,
        null_value=jnp.array([lo - eps, lo + eps], dtype=jnp.float32),
        key=key,
        alternative="greater",
        num_resamples=2000,
        method="bca",
    )
    assert float(p_below_lo) < 0.05 < float(p_above_lo)

    p_above_hi, p_below_hi = bootstrap_p_value(
        _mean,
        skewed,
        null_value=jnp.array([hi + eps, hi - eps], dtype=jnp.float32),
        key=key,
        alternative="less",
        num_resamples=2000,
        method="bca",
    )
    assert float(p_above_hi) < 0.05 < float(p_below_hi)

    p_two = bootstrap_p_value(
        _mean,
        skewed,
        null_value=jnp.asarray(lo - eps, dtype=jnp.float32),
        key=key,
        alternative="two-sided",
        num_resamples=2000,
        method="bca",
    )
    # Scaling by 2.0 is exact in binary floating point (exponent increment only).
    np.testing.assert_array_equal(p_two, jnp.float32(2.0) * p_below_lo)

    # Percentile p-value matches (1 + count(samples <= null)) / (B + 1).
    p_pct = bootstrap_p_value(
        _mean,
        skewed,
        null_value=jnp.asarray(lo, dtype=jnp.float32),
        key=key,
        alternative="greater",
        num_resamples=2000,
        method="percentile",
    )
    expected_pct = (1 + int(np.sum(np.asarray(interval.samples) <= lo))) / 2001.0
    assert_forward_error(p_pct, expected_pct, condition=1.0, what="percentile bootstrap p-value")

    # Compiles cleanly under jax.jit with zero retracing across different null thresholds.
    counter = TraceCounter()
    counted_mean = counter.wrap(_mean)
    compiled = jax.jit(
        bootstrap_p_value,
        static_argnames=("statistic", "alternative", "num_resamples", "batch_size", "method"),
    )
    # Point estimate + mapped resamples + mapped jackknife = 3 traces on initial compilation.
    with counter.expect(new_traces=3):
        p_jit_below = compiled(
            counted_mean,
            skewed,
            null_value=jnp.asarray(lo - eps, dtype=jnp.float32),
            key=key,
            alternative="greater",
            num_resamples=2000,
            batch_size=250,
            method="bca",
        )
    with counter.expect(new_traces=0):
        p_jit_above = compiled(
            counted_mean,
            skewed,
            null_value=jnp.asarray(lo + eps, dtype=jnp.float32),
            key=key,
            alternative="greater",
            num_resamples=2000,
            batch_size=250,
            method="bca",
        )

    # Same reduction layout (batch_size=250) agrees between eager and compiled to float32 precision,
    # and batched BCa preserves exact CI duality at alpha=0.05 despite a few-ULP reduction shift.
    p_eager_batched = bootstrap_p_value(
        _mean,
        skewed,
        null_value=jnp.asarray(lo - eps, dtype=jnp.float32),
        key=key,
        alternative="greater",
        num_resamples=2000,
        batch_size=250,
        method="bca",
    )
    assert_forward_error(
        p_jit_below,
        float(p_eager_batched),
        condition=1.0,
        what="jitted vs eager batched BCa p-value",
    )
    assert float(p_jit_below) < 0.05 < float(p_jit_above)

    # Degenerate constant sample returns NaN under BCa; invalid alternative raises ValueError.
    p_const = bootstrap_p_value(
        _mean,
        jnp.full(8, 3.0, dtype=jnp.float32),
        null_value=2.0,
        key=key,
        alternative="greater",
        num_resamples=32,
        method="bca",
    )
    assert np.isnan(float(p_const))

    with pytest.raises(ValueError, match="alternative"):
        bootstrap_p_value(
            _mean,
            skewed,
            null_value=0.0,
            key=key,
            alternative="invalid",  # type: ignore[arg-type]
        )


def test_bootstrap_p_value_bca_upper_tail_avoids_float32_cancellation_and_is_symmetric() -> None:
    """Direct ndtr(-z_alpha) preserves extreme upper-tail float32 accuracy and tail symmetry."""
    rng = np.random.default_rng(7)
    # Negatively skewed sample where an extreme upper-tail null yields z_alpha > 5 in float32,
    # where naive 1.0 - ndtr(z_alpha) loses precision or flushes to 0.0.
    neg_skewed = (-rng.lognormal(mean=0.0, sigma=1.5, size=80)).astype(np.float32)
    null_hi = jnp.float32(float(np.max(neg_skewed)) + 5.0)
    key = jax.random.key(23)

    p_less = bootstrap_p_value(
        _mean,
        neg_skewed,
        null_value=null_hi,
        key=key,
        alternative="less",
        num_resamples=2000,
        method="bca",
    )
    p_greater_negated = bootstrap_p_value(
        _mean,
        -neg_skewed,
        null_value=-null_hi,
        key=key,
        alternative="greater",
        num_resamples=2000,
        method="bca",
    )
    # In float32, naive 1.0 - ndtr(z_alpha) loses >4% accuracy past z=5 and flushes to 0 past z=6.
    assert 0.0 < float(p_less) < 1e-6

    with jax.enable_x64(True):
        p_less_64 = bootstrap_p_value(
            _mean,
            jnp.asarray(neg_skewed, dtype=jnp.float64),
            null_value=jnp.float64(float(null_hi)),
            key=key,
            alternative="less",
            num_resamples=2000,
            method="bca",
        )
    # Negation symmetry and float64 agreement in the far upper tail.
    assert_forward_error(
        p_less,
        float(p_greater_negated),
        condition=5.0,
        what="BCa upper-tail vs negated lower-tail symmetry",
    )
    assert_forward_error(
        p_less,
        float(p_less_64),
        condition=20.0,
        what="BCa float32 extreme upper-tail p-value vs float64",
    )


def test_bootstrap_p_value_safe_under_debug_nans_and_strict_dtype() -> None:
    """Valid BCa and percentile p-value calls trace cleanly under debug_nans and strict dtypes."""
    data = jnp.asarray([1.0, 2.0, 2.5, 4.0, 7.0, 11.0, 18.0, 29.0], dtype=jnp.float32)
    key = jax.random.key(31)
    with jax.debug_nans(True), jax.numpy_dtype_promotion("strict"):
        for method in ("bca", "percentile"):
            for alternative in ("greater", "less", "two-sided"):
                p = bootstrap_p_value(
                    _mean,
                    data,
                    null_value=jnp.float32(5.0),
                    key=key,
                    alternative=alternative,
                    num_resamples=64,
                    method=method,
                )
                assert bool(jnp.isfinite(p))
                assert 0.0 <= float(p) <= 1.0


def test_bootstrap_p_value_from_interval_matches_standalone_and_reuses_single_pass() -> None:
    """Reusing BootstrapInterval matches bootstrap_p_value exactly with zero extra statistic calls."""
    rng = np.random.default_rng(73)
    skewed = jnp.asarray(rng.lognormal(mean=0.0, sigma=0.9, size=48).astype(np.float32))
    key = jax.random.key(55)

    for method in ("bca", "percentile"):
        interval = bootstrap_interval(
            _mean, skewed, key=key, num_resamples=500, confidence=0.90, method=method
        )
        if method == "bca":
            assert interval.bias_correction is not None
            assert interval.acceleration is not None
            assert interval.bca_valid is not None
        else:
            assert interval.bias_correction is None
            assert interval.acceleration is None
            assert interval.bca_valid is None

        thresholds = jnp.array(
            [float(interval.lower), 0.0, float(interval.upper)], dtype=jnp.float32
        )
        for alternative in ("greater", "less", "two-sided"):
            reused = bootstrap_p_value_from_interval(
                interval, null_value=thresholds, alternative=alternative
            )
            standalone = bootstrap_p_value(
                _mean,
                skewed,
                null_value=thresholds,
                key=key,
                alternative=alternative,
                num_resamples=500,
                method=method,
            )
            assert_forward_error(
                reused,
                np.asarray(standalone, dtype=np.float64),
                condition=1.0,
                what=f"reused vs standalone {method} {alternative} p-value",
            )

    # Under jax.jit, computing one BCa interval plus two opposite-tail p-values traces the
    # statistic only 3 times (point + resamples + jackknife), never re-running resampling.
    counter = TraceCounter()
    counted_mean = counter.wrap(_mean)

    @jax.jit
    def fused_gate(
        data: jax.Array, rng_key: jax.Array, margin: jax.Array
    ) -> tuple[BootstrapInterval, jax.Array, jax.Array]:
        ci = bootstrap_interval(
            counted_mean, data, key=rng_key, num_resamples=128, confidence=0.90, method="bca"
        )
        p_ni = bootstrap_p_value_from_interval(ci, null_value=-margin, alternative="greater")
        p_reg = bootstrap_p_value_from_interval(ci, null_value=0.0, alternative="less")
        return ci, p_ni, p_reg

    with counter.expect(new_traces=3):
        ci_jit, p_ni_jit, p_reg_jit = fused_gate(skewed, key, jnp.float32(0.1))
    with counter.expect(new_traces=0):
        fused_gate(skewed * 2.0, jax.random.key(56), jnp.float32(0.25))

    assert bool(jnp.isfinite(ci_jit.lower))
    assert 0.0 <= float(p_ni_jit) <= 1.0
    assert 0.0 <= float(p_reg_jit) <= 1.0

    # Explicit percentile override on a BCa interval works; BCa on a percentile interval fails fast.
    bca_ci = bootstrap_interval(_mean, skewed, key=key, num_resamples=64, method="bca")
    pct_from_bca = bootstrap_p_value_from_interval(
        bca_ci, null_value=0.0, alternative="greater", method="percentile"
    )
    pct_direct = bootstrap_p_value(
        _mean,
        skewed,
        null_value=0.0,
        key=key,
        alternative="greater",
        num_resamples=64,
        method="percentile",
    )
    assert_forward_error(
        pct_from_bca,
        float(pct_direct),
        condition=1.0,
        what="percentile override on BCa BootstrapInterval",
    )

    pct_ci = bootstrap_interval(_mean, skewed, key=key, num_resamples=64, method="percentile")
    with pytest.raises(ValueError, match="method='bca' requires"):
        bootstrap_p_value_from_interval(pct_ci, null_value=0.0, method="bca")

    partial_ci = BootstrapInterval(
        value=pct_ci.value,
        lower=pct_ci.lower,
        upper=pct_ci.upper,
        samples=pct_ci.samples,
        bias_correction=jnp.float32(0.0),
    )
    with pytest.raises(ValueError, match="partial BCa parameters"):
        bootstrap_p_value_from_interval(partial_ci, null_value=0.0)

    with pytest.raises(ValueError, match="method must be"):
        bootstrap_p_value_from_interval(pct_ci, method="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="alternative must be"):
        bootstrap_p_value_from_interval(pct_ci, alternative="invalid")  # type: ignore[arg-type]

    # Strict dtype promotion + debug_nans + debug_infs cleanliness.
    with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
        ci_strict = bootstrap_interval(_mean, skewed, key=key, num_resamples=64, method="bca")
        p_strict = bootstrap_p_value_from_interval(
            ci_strict, null_value=jnp.float32(1.0), alternative="greater"
        )
        assert bool(jnp.isfinite(p_strict))
