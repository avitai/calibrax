"""Contract tests verifying shared substrax integer validation across calibrax APIs."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from calibrax.metrics.functional._unbalanced_sinkhorn import unbalanced_sinkhorn_plan
from calibrax.metrics.functional.calibration import exceedance_calibration
from calibrax.metrics.functional.generative import (
    closest_record_distances,
    dcr_share,
    distance_to_closest_record,
    inception_score_per_split,
    memorization_rate,
)
from calibrax.metrics.functional.seismic import seismic_unbalanced_ot_misfit
from calibrax.metrics.functional.statistical import autocorrelation
from calibrax.profiling.timing import compare_calls, time_calls, TimingCollector
from calibrax.statistics.diebold_mariano import diebold_mariano_test
from calibrax.statistics.sequential import (
    calibration_e_process,
    hoeffding_bentkus_upper_bound,
    wsr_upper_bound,
)


def _noop() -> int:
    return 0


def test_unbalanced_sinkhorn_max_iter_validation() -> None:
    """unbalanced_sinkhorn_plan validates max_iter via substrax.validation.validate_positive_int."""
    cost = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float32)
    with pytest.raises(TypeError, match="max_iter"):
        unbalanced_sinkhorn_plan(cost, max_iter=True)
    with pytest.raises(TypeError, match="max_iter"):
        unbalanced_sinkhorn_plan(cost, max_iter=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_iter"):
        unbalanced_sinkhorn_plan(cost, max_iter=0)
    plan_np = unbalanced_sinkhorn_plan(cost, max_iter=np.int64(50))  # type: ignore[arg-type]
    plan_py = unbalanced_sinkhorn_plan(cost, max_iter=50)
    assert jnp.all(jnp.isfinite(plan_py))
    assert jnp.array_equal(plan_np, plan_py)


def test_seismic_unbalanced_ot_max_iterations_validation() -> None:
    """seismic_unbalanced_ot_misfit validates max_iterations via validate_positive_int."""
    trace_a = jnp.array([0.0, 1.0, 2.0, 1.0, 0.0], dtype=jnp.float32)
    trace_b = jnp.array([0.0, 0.5, 1.5, 1.5, 0.5], dtype=jnp.float32)
    with pytest.raises(TypeError, match="max_iterations"):
        seismic_unbalanced_ot_misfit(trace_a, trace_b, max_iterations=True)
    with pytest.raises(TypeError, match="max_iterations"):
        seismic_unbalanced_ot_misfit(trace_a, trace_b, max_iterations=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_iterations"):
        seismic_unbalanced_ot_misfit(trace_a, trace_b, max_iterations=0)
    misfit_np = seismic_unbalanced_ot_misfit(
        trace_a,
        trace_b,
        epsilon=0.5,
        max_iterations=np.int64(50),  # type: ignore[arg-type]
    )
    misfit_py = seismic_unbalanced_ot_misfit(trace_a, trace_b, epsilon=0.5, max_iterations=50)
    assert jnp.isfinite(misfit_py)
    assert jnp.array_equal(misfit_np, misfit_py)


def test_exceedance_calibration_num_bins_validation() -> None:
    """exceedance_calibration validates num_bins via validate_positive_int."""
    probs = jnp.array([0.2, 0.8], dtype=jnp.float32)
    lo = jnp.array([0.0, 2.0], dtype=jnp.float32)
    hi = jnp.array([0.5, 3.0], dtype=jnp.float32)
    with pytest.raises(TypeError, match="num_bins"):
        exceedance_calibration(probs, lo, hi, threshold=1.0, num_bins=True)
    with pytest.raises(TypeError, match="num_bins"):
        exceedance_calibration(probs, lo, hi, threshold=1.0, num_bins=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_bins"):
        exceedance_calibration(probs, lo, hi, threshold=1.0, num_bins=0)
    assert jnp.array_equal(
        exceedance_calibration(probs, lo, hi, threshold=1.0, num_bins=np.int64(4)),  # type: ignore[arg-type]
        exceedance_calibration(probs, lo, hi, threshold=1.0, num_bins=4),
    )


def test_timing_integer_argument_validation() -> None:
    """time_calls and compare_calls validate counts via substrax.validation."""
    with pytest.raises(TypeError, match="iterations"):
        time_calls(_noop, iterations=True, warmup=0, sync=lambda _: None)
    with pytest.raises(TypeError, match="iterations"):
        time_calls(_noop, iterations=2.5, warmup=0, sync=lambda _: None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="iterations"):
        time_calls(_noop, iterations=0, warmup=0, sync=lambda _: None)
    with pytest.raises(TypeError, match="warmup"):
        time_calls(_noop, iterations=1, warmup=True, sync=lambda _: None)
    with pytest.raises(TypeError, match="warmup"):
        time_calls(_noop, iterations=1, warmup=2.5, sync=lambda _: None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="warmup"):
        time_calls(_noop, iterations=1, warmup=-1, sync=lambda _: None)
    timed = time_calls(
        _noop,
        iterations=np.int64(2),  # type: ignore[arg-type]
        warmup=np.int64(0),  # type: ignore[arg-type]
        sync=lambda _: None,
    )
    assert len(timed.samples_sec) == 2

    with pytest.raises(TypeError, match="rounds"):
        compare_calls(_noop, _noop, rounds=True, calls_per_arm=1, warmup=0, sync=lambda _: None)
    with pytest.raises(TypeError, match="rounds"):
        compare_calls(_noop, _noop, rounds=2.5, calls_per_arm=1, warmup=0, sync=lambda _: None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rounds"):
        compare_calls(_noop, _noop, rounds=0, calls_per_arm=1, warmup=0, sync=lambda _: None)
    with pytest.raises(TypeError, match="calls_per_arm"):
        compare_calls(_noop, _noop, rounds=2, calls_per_arm=True, warmup=0, sync=lambda _: None)
    with pytest.raises(TypeError, match="calls_per_arm"):
        compare_calls(_noop, _noop, rounds=2, calls_per_arm=2.5, warmup=0, sync=lambda _: None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="calls_per_arm"):
        compare_calls(_noop, _noop, rounds=2, calls_per_arm=0, warmup=0, sync=lambda _: None)
    with pytest.raises(TypeError, match="warmup"):
        compare_calls(_noop, _noop, rounds=2, calls_per_arm=1, warmup=True, sync=lambda _: None)
    with pytest.raises(TypeError, match="warmup"):
        compare_calls(_noop, _noop, rounds=2, calls_per_arm=1, warmup=2.5, sync=lambda _: None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="warmup"):
        compare_calls(_noop, _noop, rounds=2, calls_per_arm=1, warmup=-1, sync=lambda _: None)
    compared = compare_calls(
        _noop,
        _noop,
        rounds=np.int64(2),  # type: ignore[arg-type]
        calls_per_arm=np.int64(1),  # type: ignore[arg-type]
        warmup=np.int64(0),  # type: ignore[arg-type]
        sync=lambda _: None,
    )
    assert len(compared.baseline_samples_sec) == 2
    assert type(compared.rounds) is int
    assert type(compared.calls_per_arm) is int
    assert type(compared.warmup) is int


def test_timing_collector_integer_argument_validation() -> None:
    """TimingCollector validates warmup_iterations and num_batches via substrax.validation."""
    with pytest.raises(TypeError, match="warmup_iterations"):
        TimingCollector(warmup_iterations=True)
    with pytest.raises(TypeError, match="warmup_iterations"):
        TimingCollector(warmup_iterations=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="warmup_iterations"):
        TimingCollector(warmup_iterations=-1)
    collector = TimingCollector(sync_fn=lambda _: None, warmup_iterations=np.int64(1))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="num_batches"):
        collector.measure_iteration(iter([1, 2, 3]), num_batches=True)
    with pytest.raises(TypeError, match="num_batches"):
        collector.measure_iteration(iter([1, 2, 3]), num_batches=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_batches"):
        collector.measure_iteration(iter([1, 2, 3]), num_batches=-1)
    sample = collector.measure_iteration(
        iter([1, 2, 3]),
        num_batches=np.int64(2),  # type: ignore[arg-type]
    )
    assert sample.num_batches == 2


def test_sequential_integer_argument_validation() -> None:
    """Sequential bounds validate n, grid_size, and lag via validate_positive_int."""
    losses = jnp.array([0.1, 0.2, 0.3], dtype=jnp.float32)

    with pytest.raises(TypeError, match="n"):
        hoeffding_bentkus_upper_bound(0.1, n=True)
    with pytest.raises(TypeError, match="n"):
        hoeffding_bentkus_upper_bound(0.1, n=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n"):
        hoeffding_bentkus_upper_bound(0.1, n=0)
    assert jnp.array_equal(
        hoeffding_bentkus_upper_bound(0.1, n=np.int64(10)),  # type: ignore[arg-type]
        hoeffding_bentkus_upper_bound(0.1, n=10),
    )

    with pytest.raises(TypeError, match="grid_size"):
        wsr_upper_bound(losses, grid_size=True)
    with pytest.raises(TypeError, match="grid_size"):
        wsr_upper_bound(losses, grid_size=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="grid_size"):
        wsr_upper_bound(losses, grid_size=0)
    with pytest.raises(ValueError, match="grid_size"):
        wsr_upper_bound(losses, grid_size=2)
    assert jnp.array_equal(
        wsr_upper_bound(losses, grid_size=np.int64(11)),  # type: ignore[arg-type]
        wsr_upper_bound(losses, grid_size=11),
    )

    with pytest.raises(TypeError, match="lag"):
        calibration_e_process(losses, lag=True)
    with pytest.raises(TypeError, match="lag"):
        calibration_e_process(losses, lag=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lag"):
        calibration_e_process(losses, lag=0)
    res_np = calibration_e_process(losses, lag=np.int64(2))  # type: ignore[arg-type]
    res_py = calibration_e_process(losses, lag=2)
    assert jnp.array_equal(res_np.e_values, res_py.e_values)


def test_generative_statistical_and_dm_integer_validation() -> None:
    """inception_score_per_split, autocorrelation, and diebold_mariano_test use validate_positive_int."""
    probs = jnp.full((6, 3), 1.0 / 3.0, dtype=jnp.float32)
    with pytest.raises(TypeError, match="splits"):
        inception_score_per_split(probs, splits=True)
    with pytest.raises(TypeError, match="splits"):
        inception_score_per_split(probs, splits=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="splits"):
        inception_score_per_split(probs, splits=0)
    assert jnp.array_equal(
        inception_score_per_split(probs, splits=np.int64(2)),  # type: ignore[arg-type]
        inception_score_per_split(probs, splits=2),
    )

    series = jnp.arange(12, dtype=jnp.float32).reshape(1, 6, 2)
    with pytest.raises(TypeError, match="max_lag"):
        autocorrelation(series, max_lag=True)
    with pytest.raises(TypeError, match="max_lag"):
        autocorrelation(series, max_lag=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_lag"):
        autocorrelation(series, max_lag=0)
    assert jnp.array_equal(
        autocorrelation(series, max_lag=np.int64(3)),  # type: ignore[arg-type]
        autocorrelation(series, max_lag=3),
    )

    losses_a = np.array([1.2, 1.4, 1.3, 1.5, 1.6, 1.4, 1.3, 1.2, 1.5, 1.4])
    losses_b = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    with pytest.raises(TypeError, match="horizon"):
        diebold_mariano_test(losses_a, losses_b, horizon=True)
    with pytest.raises(TypeError, match="horizon"):
        diebold_mariano_test(losses_a, losses_b, horizon=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="horizon"):
        diebold_mariano_test(losses_a, losses_b, horizon=0)
    dm_np = diebold_mariano_test(losses_a, losses_b, horizon=np.int64(2))  # type: ignore[arg-type]
    dm_py = diebold_mariano_test(losses_a, losses_b, horizon=2)
    assert np.isfinite(dm_py.statistic)
    assert dm_np.statistic == dm_py.statistic

    real = jnp.array([[0.0, 1.0], [2.0, 3.0]], dtype=jnp.float32)
    gen = jnp.array([[1.0, 2.0], [2.0, 3.0]], dtype=jnp.float32)
    for fn in (closest_record_distances, distance_to_closest_record, memorization_rate):
        with pytest.raises(TypeError, match="batch_size"):
            fn(real, gen, chunk_size=True)
        with pytest.raises(TypeError, match="batch_size"):
            fn(real, gen, chunk_size=1.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="batch_size"):
            fn(real, gen, chunk_size=0)
        assert jnp.array_equal(
            fn(real, gen, chunk_size=np.int64(1)),  # type: ignore[arg-type]
            fn(real, gen, chunk_size=1),
        )
    with pytest.raises(TypeError, match="batch_size"):
        dcr_share(real, real, gen, chunk_size=True)
    with pytest.raises(ValueError, match="batch_size"):
        dcr_share(real, real, gen, chunk_size=0)
    assert jnp.array_equal(
        dcr_share(real, real, gen, chunk_size=np.int64(1)),  # type: ignore[arg-type]
        dcr_share(real, real, gen, chunk_size=1),
    )
