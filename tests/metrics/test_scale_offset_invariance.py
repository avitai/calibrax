"""Scale- and offset-invariance contract tests for Calibrax statistics (#159).

Expected values for rational statistics are computed in exact ``fractions.Fraction``
arithmetic directly from the float32 input bit patterns (converted via
``Fraction(float(v))``), and tolerances are derived from problem condition numbers
via ``substrax.testing.accuracy.{assert_forward_error, mixed_condition_number}``.
"""

from __future__ import annotations

import decimal
import math
from collections.abc import Callable
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics import calculate_all
from calibrax.metrics._utils import normalize_l2
from calibrax.metrics.functional.audio import signal_to_noise_ratio
from calibrax.metrics.functional.clustering import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from calibrax.metrics.functional.distance import cosine_distance
from calibrax.metrics.functional.generative import (
    density_weighted_precision,
    density_weighted_recall,
    manifold_precision,
    manifold_radii,
    manifold_recall,
)
from calibrax.metrics.functional.image import vendi_score
from calibrax.metrics.functional.regression import (
    explained_variance,
    r_squared,
    r_squared_adjusted,
    relative_error,
)
from calibrax.metrics.functional.seismic import (
    seismic_cross_correlation_misfit,
    seismic_l2_misfit_normalized,
    seismic_relative_model_misfit,
    seismic_velocity_ssim_misfit,
)
from calibrax.metrics.functional.statistical import (
    autocorrelation,
    concordance_correlation,
    correlation_preservation,
    kendall_tau,
    pearson_correlation,
    skewness,
    spearman_rank_correlation,
)
from calibrax.metrics.learning.angular import ArcFaceLoss, CosFaceLoss
from calibrax.metrics.learning.contrastive import NTXentLoss
from calibrax.metrics.learning.proxy import ProxyAnchorLoss, ProxyNCALoss
from calibrax.metrics.plugins.image import LPIPSMetric
from calibrax.metrics.plugins.text import BERTScoreMetric


# ---------------------------------------------------------------------------
# Exact rational reference evaluators (exact Fraction arithmetic on float32 inputs)
# ---------------------------------------------------------------------------


def _fracs(arr: np.ndarray) -> list[Fraction]:
    return [Fraction(float(v)) for v in np.asarray(arr, dtype=np.float32).ravel()]


def _exact_weighted_moments(
    xs: list[Fraction], ys: list[Fraction], ws: list[Fraction]
) -> tuple[Fraction, Fraction, Fraction, Fraction, Fraction, Fraction, Fraction]:
    """Return (w_sum, mean_x, mean_y, ss_x, ss_y, cov_xy, ss_res)."""
    w_sum = sum(ws, Fraction(0))
    mean_x = sum((w * x for w, x in zip(ws, xs, strict=True)), Fraction(0)) / w_sum
    mean_y = sum((w * y for w, y in zip(ws, ys, strict=True)), Fraction(0)) / w_sum
    dx = [x - mean_x for x in xs]
    dy = [y - mean_y for y in ys]
    ss_x = sum((w * d * d for w, d in zip(ws, dx, strict=True)), Fraction(0))
    ss_y = sum((w * d * d for w, d in zip(ws, dy, strict=True)), Fraction(0))
    cov_xy = sum((w * a * b for w, a, b in zip(ws, dx, dy, strict=True)), Fraction(0))
    ss_res = sum((w * (x - y) * (x - y) for w, x, y in zip(ws, xs, ys, strict=True)), Fraction(0))
    return w_sum, mean_x, mean_y, ss_x, ss_y, cov_xy, ss_res


def _is_nonfinite(arr: np.ndarray, active: np.ndarray) -> bool:
    return bool(np.any(~np.isfinite(arr[active])))


def _exact_pearson(p: np.ndarray, t: np.ndarray, w: np.ndarray) -> float:
    active = w > 0
    if not np.any(active) or _is_nonfinite(p, active) or _is_nonfinite(t, active):
        return float("nan")
    xs, ys, ws = _fracs(p[active]), _fracs(t[active]), _fracs(w[active])
    _, _, _, ss_x, ss_y, cov_xy, _ = _exact_weighted_moments(xs, ys, ws)
    if ss_x == 0 or ss_y == 0:
        return float("nan")
    # Use high-precision sqrt via integer/float64 on rational ratio cov^2 / (ss_x * ss_y).
    sign = -1.0 if cov_xy < 0 else (1.0 if cov_xy > 0 else 0.0)
    r_sq = (cov_xy * cov_xy) / (ss_x * ss_y)
    return sign * math.sqrt(float(r_sq))


def _exact_r_squared(p: np.ndarray, t: np.ndarray, w: np.ndarray) -> float:
    active = w > 0
    if not np.any(active) or _is_nonfinite(p, active) or _is_nonfinite(t, active):
        return float("nan")
    xs, ys, ws = _fracs(p[active]), _fracs(t[active]), _fracs(w[active])
    _, _, _, _, ss_y, _, ss_res = _exact_weighted_moments(xs, ys, ws)
    if ss_y == 0:
        return float("nan")
    return float(Fraction(1) - ss_res / ss_y)


def _exact_r_squared_adjusted(
    p: np.ndarray, t: np.ndarray, w: np.ndarray, n_obs: int, num_predictors: int = 2
) -> float:
    dof = n_obs - num_predictors - 1
    if dof <= 0:
        return float("nan")
    active = w > 0
    if not np.any(active) or _is_nonfinite(p, active) or _is_nonfinite(t, active):
        return float("nan")
    xs, ys, ws = _fracs(p[active]), _fracs(t[active]), _fracs(w[active])
    _, _, _, _, ss_y, _, ss_res = _exact_weighted_moments(xs, ys, ws)
    if ss_y == 0:
        return float("nan")
    one_minus_r2 = ss_res / ss_y
    return float(Fraction(1) - one_minus_r2 * Fraction(n_obs - 1, dof))


def _exact_explained_variance(p: np.ndarray, t: np.ndarray, w: np.ndarray) -> float:
    active = w > 0
    if not np.any(active) or _is_nonfinite(p, active) or _is_nonfinite(t, active):
        return float("nan")
    xs, ys, ws = _fracs(p[active]), _fracs(t[active]), _fracs(w[active])
    diffs = [y - x for x, y in zip(xs, ys, strict=True)]
    _, _, _, ss_diff, ss_y, _, _ = _exact_weighted_moments(diffs, ys, ws)
    if ss_y == 0:
        return float("nan")
    return float(Fraction(1) - ss_diff / ss_y)


def _exact_concordance(p: np.ndarray, t: np.ndarray, w: np.ndarray) -> float:
    active = w > 0
    if not np.any(active) or _is_nonfinite(p, active) or _is_nonfinite(t, active):
        return float("nan")
    xs, ys, ws = _fracs(p[active]), _fracs(t[active]), _fracs(w[active])
    w_sum, mean_x, mean_y, ss_x, ss_y, cov_xy, _ = _exact_weighted_moments(xs, ys, ws)
    denom = ss_x / w_sum + ss_y / w_sum + (mean_x - mean_y) ** 2
    if denom == 0:
        return float("nan")
    return float((Fraction(2) * cov_xy / w_sum) / denom)


def _exact_kendall(p: np.ndarray, t: np.ndarray, w: np.ndarray) -> float:
    active = w > 0
    if not np.any(active) or np.any(np.isnan(p[active])) or np.any(np.isnan(t[active])):
        return float("nan")
    # Infinities are ordered like any other value in rank statistics (matching scipy).
    xs = [float(v) for v in p[active]]
    ys = [float(v) for v in t[active]]
    ws = _fracs(w[active])
    n = len(xs)
    concordant = Fraction(0)
    total = Fraction(0)
    tied_x = Fraction(0)
    tied_y = Fraction(0)
    for i in range(n):
        for j in range(i + 1, n):
            pw = ws[i] * ws[j]
            total += pw
            x_eq = xs[i] == xs[j]
            y_eq = ys[i] == ys[j]
            if x_eq:
                tied_x += pw
            if y_eq:
                tied_y += pw
            if not x_eq and not y_eq:
                concordant += pw if (xs[i] > xs[j]) == (ys[i] > ys[j]) else -pw
    untied_x = total - tied_x
    untied_y = total - tied_y
    if untied_x <= 0 or untied_y <= 0:
        return float("nan")
    sign = -1.0 if concordant < 0 else (1.0 if concordant > 0 else 0.0)
    return sign * math.sqrt(float((concordant * concordant) / (untied_x * untied_y)))


def _exact_cosine_distance(p: np.ndarray, t: np.ndarray) -> float:
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(t))):
        return float("nan")
    xs, ys = _fracs(p), _fracs(t)
    nx2 = sum((x * x for x in xs), Fraction(0))
    ny2 = sum((y * y for y in ys), Fraction(0))
    if nx2 == 0 or ny2 == 0:
        return float("nan")
    dot = sum((x * y for x, y in zip(xs, ys, strict=True)), Fraction(0))
    # Evaluate 1 - dot / sqrt(nx2 * ny2) in 60-digit Decimal so small angles (~1e-14)
    # do not lose precision to float64 1 - cos(theta) cancellation.
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        d_dot = decimal.Decimal(dot.numerator) / decimal.Decimal(dot.denominator)
        d_nx2 = decimal.Decimal(nx2.numerator) / decimal.Decimal(nx2.denominator)
        d_ny2 = decimal.Decimal(ny2.numerator) / decimal.Decimal(ny2.denominator)
        return float(decimal.Decimal(1) - d_dot / (d_nx2 * d_ny2).sqrt())


# ---------------------------------------------------------------------------
# Float64 JAX smooth formulas for condition numbers and gradient references
# ---------------------------------------------------------------------------


def _f64_pearson(p: jax.Array, t: jax.Array, w: jax.Array) -> jax.Array:
    ws = jnp.sum(w)
    mp = jnp.sum(w * p) / ws
    mt = jnp.sum(w * t) / ws
    dp, dt = p - mp, t - mt
    return jnp.sum(w * dp * dt) / (jnp.sqrt(jnp.sum(w * dp**2)) * jnp.sqrt(jnp.sum(w * dt**2)))


def _f64_r_squared(p: jax.Array, t: jax.Array, w: jax.Array) -> jax.Array:
    ws = jnp.sum(w)
    mt = jnp.sum(w * t) / ws
    return 1.0 - jnp.sum(w * (p - t) ** 2) / jnp.sum(w * (t - mt) ** 2)


def _f64_explained_variance(p: jax.Array, t: jax.Array, w: jax.Array) -> jax.Array:
    ws = jnp.sum(w)
    d = t - p
    md = jnp.sum(w * d) / ws
    mt = jnp.sum(w * t) / ws
    return 1.0 - jnp.sum(w * (d - md) ** 2) / jnp.sum(w * (t - mt) ** 2)


def _f64_concordance(p: jax.Array, t: jax.Array, w: jax.Array) -> jax.Array:
    ws = jnp.sum(w)
    mp = jnp.sum(w * p) / ws
    mt = jnp.sum(w * t) / ws
    dp, dt = p - mp, t - mt
    cov = jnp.sum(w * dp * dt) / ws
    vp = jnp.sum(w * dp**2) / ws
    vt = jnp.sum(w * dt**2) / ws
    return 2.0 * cov / (vp + vt + (mp - mt) ** 2)


def _f64_cosine_distance(p: jax.Array, t: jax.Array) -> jax.Array:
    return 1.0 - jnp.dot(p, t) / (jnp.linalg.norm(p) * jnp.linalg.norm(t))


# ---------------------------------------------------------------------------
# Parametrized case table required by #159
# ---------------------------------------------------------------------------


def _build_cases() -> list[tuple[str, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(159)
    n = 32
    base_t = rng.standard_normal(n).astype(np.float32)
    base_p = (0.85 * base_t + 0.35 * rng.standard_normal(n)).astype(np.float32)

    cases: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("unit_scale", base_p, base_t),
    ]
    for scale in (1e-30, 1e-6, 1e-3, 1e6, 1e30):
        s = np.float32(scale)
        cases.append(
            (f"scale_{scale:g}", (base_p * s).astype(np.float32), (base_t * s).astype(np.float32))
        )

    # Mean that overflows float32 sum (n=32, values near 0.5 * finfo.max -> sum ~ 16 * finfo.max).
    big = np.float32(0.5 * np.finfo(np.float32).max)
    half_big = np.float32(0.25 * np.finfo(np.float32).max)
    overflow_t = np.where(np.arange(n) % 2 == 0, big, half_big).astype(np.float32)
    overflow_p = np.where(np.arange(n) % 3 == 0, big, half_big).astype(np.float32)
    cases.append(("mean_overflow", overflow_p, overflow_t))

    for offset in (1e2, 1e4, 1e6):
        off = np.float32(offset)
        cases.append(
            (
                f"offset_{offset:g}",
                (base_p + off).astype(np.float32),
                (base_t + off).astype(np.float32),
            )
        )

    # Single large outlier (1e7).
    out_p = base_p.copy()
    out_t = base_t.copy()
    out_p[0] = np.float32(1e7)
    out_t[0] = np.float32(1e7)
    cases.append(("outlier_1e7", out_p, out_t))

    # One ULP from constant.
    one = np.float32(1.0)
    one_plus = np.nextafter(one, np.float32(2.0))
    one_ulp_t = np.where(np.arange(n) % 2 == 0, one, one_plus).astype(np.float32)
    one_ulp_p = np.where(np.arange(n) % 2 == 0, one_plus, one).astype(np.float32)
    cases.append(("one_ulp_from_constant", one_ulp_p, one_ulp_t))

    # Alternating pair from #159: [0.9, 0.90000004] * 8 against its reverse (exact r=-1, R^2=-3).
    alt = np.tile(np.array([0.9, 0.90000004], dtype=np.float32), 8)
    cases.append(("alternating_pair_0.9", alt[::-1].copy(), alt))

    # Constant target (non-dyadic 0.1 repeated).
    const_01 = np.full(n, np.float32(0.1), dtype=np.float32)
    cases.append(("constant_target_0.1", base_p, const_01))
    cases.append(("constant_pred_0.1", const_01, base_t))
    cases.append(("both_constant_equal", const_01, const_01.copy()))
    cases.append(("both_constant_different", np.full(n, np.float32(2.0)), const_01))

    # Constant paired with NaN and with Inf.
    with_nan = base_p.copy()
    with_nan[3] = np.float32(np.nan)
    with_inf = base_p.copy()
    with_inf[3] = np.float32(np.inf)
    cases.append(("constant_with_nan", with_nan, const_01))
    cases.append(("constant_with_inf", with_inf, const_01))
    return cases


CASES = _build_cases()


def _assert_matches_exact(
    got: jax.Array,
    expected: float,
    f64_fn: Callable[[jax.Array, jax.Array], jax.Array] | None,
    p_np: np.ndarray,
    t_np: np.ndarray,
    label: str,
) -> None:
    if math.isnan(expected):
        assert bool(jnp.isnan(got)), f"{label}: expected NaN, got {float(got)}"
        return
    if expected == 0.0:
        limit = 30.0 * float(np.finfo(np.float32).eps)
        assert abs(float(got)) <= limit, f"{label}: expected 0.0, got {float(got)}"
        return
    if f64_fn is None:
        assert_forward_error(got, np.float64(expected), condition=1.0, what=label)
        return
    with jax.enable_x64(True):
        p64 = jnp.asarray(p_np, dtype=jnp.float64)
        t64 = jnp.asarray(t_np, dtype=jnp.float64)
        cond = float(mixed_condition_number(f64_fn, p64, t64))
    assert_forward_error(got, np.float64(expected), condition=max(cond, 1.0), what=label)


class TestScaleOffsetInvarianceCoreTable:
    """Parametrized exact-Fraction table across scales, offsets, outliers, and constants."""

    @pytest.mark.parametrize(("case_name", "p_np", "t_np"), CASES, ids=[c[0] for c in CASES])
    @pytest.mark.parametrize("weight_mode", ["none", "w_1", "w_1e-9", "mask"])
    def test_paired_statistics_match_exact_rational_reference(
        self, case_name: str, p_np: np.ndarray, t_np: np.ndarray, weight_mode: str
    ) -> None:
        n = p_np.size
        rng = np.random.default_rng(777)
        if weight_mode == "none":
            mask_arg = None
            weights_arg = None
            w_np = np.ones(n, dtype=np.float32)
            n_obs = n
        elif weight_mode == "mask":
            keep_np = np.ones(n, dtype=bool)
            keep_np[-2:] = False
            mask_arg = jnp.asarray(keep_np)
            weights_arg = None
            w_np = keep_np.astype(np.float32)
            n_obs = int(keep_np.sum())
        else:
            scale_w = np.float32(1.0 if weight_mode == "w_1" else 1e-9)
            w_np = (rng.uniform(0.5, 2.5, size=n).astype(np.float32) * scale_w).astype(np.float32)
            mask_arg = None
            weights_arg = jnp.asarray(w_np)
            n_obs = n

        p = jnp.asarray(p_np)
        t = jnp.asarray(t_np)
        kw = {"mask": mask_arg, "weights": weights_arg}
        active = w_np > 0
        w_active_np = w_np[active]

        def _with_w(
            fn: Callable[[jax.Array, jax.Array, jax.Array], jax.Array],
        ) -> Callable[[jax.Array, jax.Array], jax.Array]:
            return lambda a, b: fn(a, b, jnp.asarray(w_active_np, dtype=jnp.float64))

        # 1. pearson_correlation
        exp_pearson = _exact_pearson(p_np, t_np, w_np)
        got_pearson = pearson_correlation(p, t, **kw)
        _assert_matches_exact(
            got_pearson,
            exp_pearson,
            None if math.isnan(exp_pearson) else _with_w(_f64_pearson),
            p_np[active],
            t_np[active],
            f"pearson[{case_name}, {weight_mode}]",
        )

        # 2. r_squared
        exp_r2 = _exact_r_squared(p_np, t_np, w_np)
        got_r2 = r_squared(p, t, **kw)
        _assert_matches_exact(
            got_r2,
            exp_r2,
            None if math.isnan(exp_r2) else _with_w(_f64_r_squared),
            p_np[active],
            t_np[active],
            f"r_squared[{case_name}, {weight_mode}]",
        )

        # 3. r_squared_adjusted
        exp_r2a = _exact_r_squared_adjusted(p_np, t_np, w_np, n_obs=n_obs, num_predictors=2)
        got_r2a = r_squared_adjusted(p, t, num_predictors=2, **kw)
        _assert_matches_exact(
            got_r2a,
            exp_r2a,
            None
            if math.isnan(exp_r2a)
            else lambda a, b: (
                1.0
                - (1.0 - _f64_r_squared(a, b, jnp.asarray(w_active_np, dtype=jnp.float64)))
                * (n_obs - 1)
                / (n_obs - 3)
            ),
            p_np[active],
            t_np[active],
            f"r_squared_adjusted[{case_name}, {weight_mode}]",
        )

        # 4. concordance_correlation
        exp_ccc = _exact_concordance(p_np, t_np, w_np)
        got_ccc = concordance_correlation(p, t, **kw)
        _assert_matches_exact(
            got_ccc,
            exp_ccc,
            None if math.isnan(exp_ccc) else _with_w(_f64_concordance),
            p_np[active],
            t_np[active],
            f"concordance[{case_name}, {weight_mode}]",
        )

        # 5. kendall_tau
        exp_tau = _exact_kendall(p_np, t_np, w_np)
        got_tau = kendall_tau(p, t, **kw)
        _assert_matches_exact(
            got_tau,
            exp_tau,
            None,
            p_np[active],
            t_np[active],
            f"kendall_tau[{case_name}, {weight_mode}]",
        )

        # 6. Unweighted-only metrics (explained_variance, cosine_distance)
        if weight_mode == "none":
            exp_ev = _exact_explained_variance(p_np, t_np, w_np)
            got_ev = explained_variance(p, t)
            _assert_matches_exact(
                got_ev,
                exp_ev,
                None if math.isnan(exp_ev) else _with_w(_f64_explained_variance),
                p_np,
                t_np,
                f"explained_variance[{case_name}]",
            )

            exp_cos = _exact_cosine_distance(p_np, t_np)
            got_cos = cosine_distance(p, t)
            _assert_matches_exact(
                got_cos,
                exp_cos,
                None if math.isnan(exp_cos) else _f64_cosine_distance,
                p_np,
                t_np,
                f"cosine_distance[{case_name}]",
            )

    def test_alternating_pair_exact_values(self) -> None:
        alt = jnp.tile(jnp.array([0.9, 0.90000004], dtype=jnp.float32), 8)
        rev = alt[::-1]
        assert_forward_error(
            pearson_correlation(rev, alt), np.float64(-1.0), condition=1.0, what="alt pearson"
        )
        assert_forward_error(
            r_squared(rev, alt), np.float64(-3.0), condition=1.0, what="alt r_squared"
        )
        assert_forward_error(
            explained_variance(rev, alt),
            np.float64(-3.0),
            condition=1.0,
            what="alt explained_variance",
        )

    def test_gradients_and_transforms_on_defined_and_undefined_inputs(self) -> None:
        rng = np.random.default_rng(1590)
        t_np = rng.standard_normal(16).astype(np.float32)
        p_np = (0.7 * t_np + 0.4 * rng.standard_normal(16)).astype(np.float32)
        scale = np.float32(1e-6)
        p_small = jnp.asarray((p_np * scale).astype(np.float32))
        t_small = jnp.asarray((t_np * scale).astype(np.float32))
        const = jnp.full((16,), jnp.float32(0.1))

        for name, fn, f64_fn in (
            ("pearson", pearson_correlation, lambda a, b: _f64_pearson(a, b, jnp.ones_like(a))),
            ("r_squared", r_squared, lambda a, b: _f64_r_squared(a, b, jnp.ones_like(a))),
            (
                "explained_variance",
                explained_variance,
                lambda a, b: _f64_explained_variance(a, b, jnp.ones_like(a)),
            ),
            (
                "concordance",
                concordance_correlation,
                lambda a, b: _f64_concordance(a, b, jnp.ones_like(a)),
            ),
            ("cosine_distance", cosine_distance, _f64_cosine_distance),
        ):
            with jax.enable_x64(True):
                p64 = jnp.asarray((p_np * scale).astype(np.float32), dtype=jnp.float64)
                t64 = jnp.asarray((t_np * scale).astype(np.float32), dtype=jnp.float64)
                g64_fn = jax.grad(f64_fn, argnums=0)
                ref_grad = np.asarray(g64_fn(p64, t64), dtype=np.float64)
                cond = float(mixed_condition_number(g64_fn, p64, t64))

            got_grad = jax.jit(jax.grad(fn, argnums=0))(p_small, t_small)
            assert_forward_error(
                got_grad,
                ref_grad,
                condition=max(cond, 1.0),
                what=f"grad({name}) at scale 1e-6",
            )

            # jit and vmap agreement on a 2-row batch.
            pb = jnp.stack([p_small, p_small * jnp.float32(2.0)], axis=0)
            tb = jnp.stack([t_small, t_small * jnp.float32(2.0)], axis=0)
            vmapped = jax.jit(jax.vmap(fn))(pb, tb)
            assert vmapped.shape == (2,)
            assert bool(jnp.all(jnp.isfinite(vmapped)))

            # Undefined input gives NaN with exact 0.0 gradient.
            undef_p, undef_t = (
                (jnp.zeros_like(const), const) if name == "cosine_distance" else (const, const)
            )
            val_undef, grad_undef = jax.value_and_grad(fn, argnums=0)(undef_p, undef_t)
            assert bool(jnp.isnan(val_undef)), f"{name}: expected NaN for undefined input"
            assert bool(jnp.all(jnp.isfinite(grad_undef))), f"{name}: non-finite grad at NaN"
            assert float(jnp.max(jnp.abs(grad_undef))) == 0.0, f"{name}: expected zero grad at NaN"


class TestScaleOffsetInvarianceAdditionalSites:
    """Scale and offset invariance across the additional modules listed in #159."""

    @pytest.mark.parametrize("scale", [1e-30, 1e-6, 1e6, 1e30])
    def test_signal_to_noise_ratio_is_scale_invariant(self, scale: float) -> None:
        rng = np.random.default_rng(1591)
        sig = jnp.asarray(rng.standard_normal(128).astype(np.float32))
        noise = jnp.asarray((0.1 * rng.standard_normal(128)).astype(np.float32))
        s = jnp.asarray(scale, dtype=jnp.float32)
        with jax.enable_x64(True):
            s64 = jnp.asarray(np.asarray(sig * s), dtype=jnp.float64)
            n64 = jnp.asarray(np.asarray(noise * s), dtype=jnp.float64)

            def _f64_snr(a: jax.Array, b: jax.Array) -> jax.Array:
                return 10.0 * jnp.log10(jnp.mean(a**2) / jnp.mean(b**2))

            expected = float(_f64_snr(s64, n64))
            cond = float(mixed_condition_number(_f64_snr, s64, n64))
        got = signal_to_noise_ratio(sig * s, noise * s)
        assert_forward_error(
            got, np.float64(expected), condition=max(cond, 1.0), what=f"snr scale={scale:g}"
        )

    @pytest.mark.parametrize("scale", [1e-25, 1e-5, 1e25])
    def test_autocorrelation_is_scale_and_offset_invariant(self, scale: float) -> None:
        t = jnp.linspace(0.0, 4.0 * jnp.pi, 128, dtype=jnp.float32)
        base = jnp.sin(t).reshape(1, 128, 1)
        with jax.enable_x64(True):
            base64 = jnp.asarray(np.asarray(base), dtype=jnp.float64)
            ref64 = np.asarray(autocorrelation(base64, max_lag=5), dtype=np.float64)
            cond_s = float(mixed_condition_number(lambda x: autocorrelation(x, max_lag=5), base64))
            shifted_in = base + jnp.float32(1e5)
            shifted64 = jnp.asarray(np.asarray(shifted_in), dtype=jnp.float64)
            ref_shift64 = np.asarray(autocorrelation(shifted64, max_lag=5), dtype=np.float64)
            cond_off = float(
                mixed_condition_number(lambda x: autocorrelation(x, max_lag=5), shifted64)
            )
        scaled = autocorrelation(base * jnp.asarray(scale, dtype=jnp.float32), max_lag=5)
        assert_forward_error(
            scaled, ref64, condition=max(cond_s, 1.0), what=f"autocorrelation scale={scale:g}"
        )
        shifted = autocorrelation(shifted_in, max_lag=5)
        assert_forward_error(
            shifted, ref_shift64, condition=max(cond_off, 1.0), what="autocorrelation offset=1e5"
        )

    def test_correlation_preservation_at_extreme_scales_and_offsets(self) -> None:
        rng = np.random.default_rng(1592)
        real = jnp.asarray(rng.standard_normal((32, 3)).astype(np.float32))
        gen = jnp.asarray((real * 0.8 + 0.2 * rng.standard_normal((32, 3))).astype(np.float32))
        for label, r_in, g_in in (
            ("scale_1e-30", real * jnp.float32(1e-30), gen * jnp.float32(1e-30)),
            ("scale_1e30", real * jnp.float32(1e30), gen * jnp.float32(1e30)),
            ("offset_1e5", real + jnp.float32(1e5), gen + jnp.float32(1e5)),
        ):
            with jax.enable_x64(True):
                r64 = jnp.asarray(np.asarray(r_in), dtype=jnp.float64)
                g64 = jnp.asarray(np.asarray(g_in), dtype=jnp.float64)
                ref64 = float(correlation_preservation(r64, g64))
                cond = float(mixed_condition_number(correlation_preservation, r64, g64))
            assert_forward_error(
                correlation_preservation(r_in, g_in),
                np.float64(ref64),
                condition=max(cond, 1.0),
                what=f"correlation_preservation {label}",
            )

    def test_seismic_ncc_and_ssim_scale_and_offset_invariance(self) -> None:
        t = jnp.linspace(0.0, 6.0 * jnp.pi, 128, dtype=jnp.float32)
        a = jnp.sin(t)
        b = jnp.sin(t + 0.3) + jnp.float32(0.4) * jnp.cos(jnp.float32(2.0) * t)
        for label, a_in, b_in in (
            ("scale_1e-30", a * jnp.float32(1e-30), b * jnp.float32(1e-30)),
            ("scale_1e-6", a * jnp.float32(1e-6), b * jnp.float32(1e-6)),
            ("scale_1e30", a * jnp.float32(1e30), b * jnp.float32(1e30)),
            ("offset_1e5", a + jnp.float32(1e5), b + jnp.float32(1e5)),
        ):
            with jax.enable_x64(True):
                a64 = jnp.asarray(np.asarray(a_in), dtype=jnp.float64)
                b64 = jnp.asarray(np.asarray(b_in), dtype=jnp.float64)
                ref64 = float(seismic_cross_correlation_misfit(a64, b64))
                cond = float(mixed_condition_number(seismic_cross_correlation_misfit, a64, b64))
            assert_forward_error(
                seismic_cross_correlation_misfit(a_in, b_in),
                np.float64(ref64),
                condition=max(cond, 1.0),
                what=f"seismic_ncc {label}",
            )
        # Documented flat-trace behaviour preserved with exact constancy check.
        flat = jnp.full((128,), jnp.float32(0.1))
        assert float(seismic_cross_correlation_misfit(flat, flat)) == 0.0
        assert float(seismic_cross_correlation_misfit(flat, a)) == 1.0

        # Velocity SSIM at tiny scale 1e-12 matches float64 reference (no _EPSILON max_val floor).
        grid = jnp.linspace(0.0, 1.0, 32 * 32, dtype=jnp.float32).reshape(32, 32)
        pred_v = grid + jnp.float32(0.05) * jnp.sin(grid * 10.0)
        tiny = jnp.float32(1e-12)
        with jax.enable_x64(True):
            pv64 = jnp.asarray(np.asarray(pred_v * tiny), dtype=jnp.float64)
            gv64 = jnp.asarray(np.asarray(grid * tiny), dtype=jnp.float64)
            ref_ssim64 = float(seismic_velocity_ssim_misfit(pv64, gv64))
            cond_ssim = float(mixed_condition_number(seismic_velocity_ssim_misfit, pv64, gv64))
        assert_forward_error(
            seismic_velocity_ssim_misfit(pred_v * tiny, grid * tiny),
            np.float64(ref_ssim64),
            condition=max(cond_ssim, 1.0),
            what="seismic_velocity_ssim scale=1e-12",
        )

    @pytest.mark.parametrize("scale", [2.0**-80, 2.0**80, 1e-12, 1e-25, 1e25])
    def test_density_weighted_coverage_is_scale_invariant(self, scale: float) -> None:
        rng = np.random.default_rng(1593)
        real = jnp.asarray(rng.standard_normal((24, 4)).astype(np.float32))
        gen = jnp.asarray((0.8 * rng.standard_normal((24, 4))).astype(np.float32))
        s = jnp.asarray(scale, dtype=jnp.float32)
        got_p = density_weighted_precision(real * s, gen * s, k=3)
        got_r = density_weighted_recall(real * s, gen * s, k=3)
        if scale in (2.0**-80, 2.0**80):
            assert float(got_p) == float(density_weighted_precision(real, gen, k=3))
            assert float(got_r) == float(density_weighted_recall(real, gen, k=3))
            return
        with jax.enable_x64(True):
            r64 = jnp.asarray(np.asarray(real * s), dtype=jnp.float64)
            g64 = jnp.asarray(np.asarray(gen * s), dtype=jnp.float64)
            ref_p64 = float(density_weighted_precision(r64, g64, k=3))
            ref_r64 = float(density_weighted_recall(r64, g64, k=3))
        assert_forward_error(
            got_p, np.float64(ref_p64), condition=1.0, what=f"dw_precision scale={scale:g}"
        )
        assert_forward_error(
            got_r, np.float64(ref_r64), condition=1.0, what=f"dw_recall scale={scale:g}"
        )

    @pytest.mark.parametrize("scale", [1e-30, 1e-9, 1.0, 1e30])
    def test_vendi_score_is_scale_invariant(self, scale: float) -> None:
        eye4 = jnp.eye(4, dtype=jnp.float32) * jnp.asarray(scale, dtype=jnp.float32)
        assert float(vendi_score(eye4)) == 4.0

    def test_calculate_all_delegates_relative_error_and_explained_variance(self) -> None:
        rng = np.random.default_rng(1594)
        t = jnp.asarray((rng.standard_normal(32) * 1e-6).astype(np.float32))
        p = jnp.asarray(((np.asarray(t) * 0.9) + rng.standard_normal(32) * 1e-7).astype(np.float32))
        results = calculate_all(p, t)
        assert float(results["relative_error"]) == float(relative_error(p, t))
        assert float(results["explained_variance"]) == float(explained_variance(p, t))
        const = jnp.full((32,), jnp.float32(0.1))
        const_results = calculate_all(p, const)
        assert bool(jnp.isnan(const_results["r_squared"]))
        assert bool(jnp.isnan(const_results["explained_variance"]))

    @pytest.mark.parametrize("scale", [2.0**-100, 2.0**-30, 2.0**30, 2.0**100])
    def test_unit_vector_normalization_in_learning_and_plugins(self, scale: float) -> None:
        rng = np.random.default_rng(1595)
        emb = jnp.asarray(rng.standard_normal((8, 16)).astype(np.float32))
        labels = jnp.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=jnp.int32)
        s = jnp.asarray(scale, dtype=jnp.float32)

        for loss_name, loss_obj in (
            ("ArcFaceLoss", ArcFaceLoss(num_classes=4, embedding_dim=16, rngs=nnx.Rngs(0))),
            ("CosFaceLoss", CosFaceLoss(num_classes=4, embedding_dim=16, rngs=nnx.Rngs(1))),
            ("NTXentLoss", NTXentLoss()),
            ("ProxyNCALoss", ProxyNCALoss(num_classes=4, embedding_dim=16, rngs=nnx.Rngs(2))),
            ("ProxyAnchorLoss", ProxyAnchorLoss(num_classes=4, embedding_dim=16, rngs=nnx.Rngs(3))),
        ):
            assert float(loss_obj(emb * s, labels)) == float(loss_obj(emb, labels)), (
                f"{loss_name} scale={scale:g}"
            )

        # BERTScoreMetric: bit-exact invariant to power-of-two token-embedding scale.
        cand = jnp.asarray(rng.standard_normal((5, 8)).astype(np.float32))
        ref_tok = jnp.asarray(rng.standard_normal((5, 8)).astype(np.float32))
        bs_unit = BERTScoreMetric()
        bs_unit.update(candidate_embeddings=cand, reference_embeddings=ref_tok)
        bs_scaled = BERTScoreMetric()
        bs_scaled.update(candidate_embeddings=cand * s, reference_embeddings=ref_tok * s)
        assert bs_scaled.compute()["bertscore_f1"] == bs_unit.compute()["bertscore_f1"]

        # LPIPSMetric: large power-of-two feature scale does not overflow norm to 0.
        if scale >= 2.0**30:
            lpips = LPIPSMetric(feature_channels=(8,), pretrained=False, rngs=nnx.Rngs(4))
            lpips.load_weights([jnp.ones((8,), dtype=jnp.float32)])
            fa = jnp.asarray(rng.standard_normal((1, 4, 4, 8)).astype(np.float32))
            fb = jnp.asarray(rng.standard_normal((1, 4, 4, 8)).astype(np.float32))
            d_unit = float(lpips.compute_per_sample([fa], [fb])[0])
            d_big = float(lpips.compute_per_sample([fa * s], [fb * s])[0])
            assert d_big == d_unit

    def test_jitted_2e38_avoids_xla_double_division_overflow(self) -> None:
        for n in (3, 64, 4096):
            for val in (2e38, 3.3e38):
                x = jnp.full((n,), jnp.float32(val))
                y = jnp.full((n,), jnp.float32(-val))
                normed = jax.jit(normalize_l2)(x)
                assert_forward_error(
                    jnp.linalg.norm(normed),
                    np.float64(1.0),
                    condition=1.0,
                    what=f"normalize_l2 n={n} val={val:g}",
                )
                assert_forward_error(
                    jax.jit(cosine_distance)(x, y),
                    np.float64(2.0),
                    condition=1.0,
                    what=f"cosine_distance opposite n={n} val={val:g}",
                )
                assert float(jax.jit(cosine_distance)(x, x)) == 0.0

    def test_nan_and_inf_propagate_across_all_sites_eager_and_jit(self) -> None:
        """One NaN or Inf must never collapse to a finite or wrong-signed score."""
        rng = np.random.default_rng(1596)
        base = rng.standard_normal(32).astype(np.float32)
        noise = (0.1 * rng.standard_normal(32)).astype(np.float32)
        seq = np.sin(np.linspace(0.0, 4.0 * np.pi, 32, dtype=np.float32)).reshape(1, 32, 1)
        emb = rng.standard_normal((8, 16)).astype(np.float32)
        labels = jnp.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=jnp.int32)
        eye4 = np.eye(4, dtype=np.float32)

        arc = ArcFaceLoss(num_classes=4, embedding_dim=16, rngs=nnx.Rngs(10))
        cos = CosFaceLoss(num_classes=4, embedding_dim=16, rngs=nnx.Rngs(11))
        ntx = NTXentLoss()
        pnca = ProxyNCALoss(num_classes=4, embedding_dim=16, rngs=nnx.Rngs(12))
        panch = ProxyAnchorLoss(num_classes=4, embedding_dim=16, rngs=nnx.Rngs(13))

        for bad_val in (np.float32(np.nan), np.float32(np.inf)):
            # autocorrelation
            seq_bad = seq.copy()
            seq_bad[0, 3, 0] = bad_val
            for fn in (
                lambda s: autocorrelation(s, max_lag=3),
                jax.jit(lambda s: autocorrelation(s, max_lag=3)),
            ):
                out = fn(jnp.asarray(seq_bad))
                assert bool(jnp.all(jnp.isnan(out))), f"autocorrelation({bad_val}): {out}"

            # signal_to_noise_ratio: NaN/Inf in signal or in noise -> NaN
            sig_bad = base.copy()
            sig_bad[2] = bad_val
            noise_bad = noise.copy()
            noise_bad[2] = bad_val
            for fn in (signal_to_noise_ratio, jax.jit(signal_to_noise_ratio)):
                out_s = fn(jnp.asarray(sig_bad), jnp.asarray(noise))
                out_n = fn(jnp.asarray(base), jnp.asarray(noise_bad))
                if math.isnan(float(bad_val)):
                    assert bool(jnp.isnan(out_s)), f"snr(nan, noise)={out_s}"
                    assert bool(jnp.isnan(out_n)), f"snr(sig, nan)={out_n}"
                else:
                    assert bool(jnp.isnan(out_s)), f"snr(inf, noise)={out_s}"
                    assert bool(jnp.isnan(out_n)), f"snr(sig, inf)={out_n}"

            # normalize_l2 & all metric-learning losses + BERTScore
            emb_bad = emb.copy()
            emb_bad[1, 2] = bad_val
            emb_bad_j = jnp.asarray(emb_bad)
            for fn in (normalize_l2, jax.jit(normalize_l2)):
                normed_bad = fn(emb_bad_j)
                assert bool(jnp.all(jnp.isnan(normed_bad[1]))), f"normalize_l2({bad_val})"
            for loss_name, loss_obj in (
                ("ArcFace", arc),
                ("CosFace", cos),
                ("NTXent", ntx),
                ("ProxyNCA", pnca),
                ("ProxyAnchor", panch),
            ):
                for call in (
                    lambda e, lo=loss_obj: lo(e, labels),
                    nnx.jit(lambda e, lo=loss_obj: lo(e, labels)),
                ):
                    lv = call(emb_bad_j)
                    assert bool(jnp.isnan(lv)), f"{loss_name}({bad_val})={lv}"

            cand_bad = rng.standard_normal((5, 8)).astype(np.float32)
            cand_bad[0, 0] = bad_val
            ref_tok = rng.standard_normal((5, 8)).astype(np.float32)
            bs = BERTScoreMetric()
            bs.update(
                candidate_embeddings=jnp.asarray(cand_bad),
                reference_embeddings=jnp.asarray(ref_tok),
            )
            assert math.isnan(bs.compute()["bertscore_f1"]), f"BERTScore({bad_val})"

            # vendi_score
            sim_bad = eye4.copy()
            sim_bad[0, 1] = bad_val
            sim_bad[1, 0] = bad_val
            for fn in (vendi_score, jax.jit(vendi_score)):
                vs = fn(jnp.asarray(sim_bad))
                assert bool(jnp.isnan(vs)), f"vendi_score({bad_val})={vs}"

    def test_kendall_tau_orders_infinities(self) -> None:
        """Infinities carry an order in rank statistics, matching scipy.stats.kendalltau."""
        a = jnp.array([1.0, 2.0, 3.0, jnp.inf], dtype=jnp.float32)
        b = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
        assert float(kendall_tau(a, b)) == 1.0
        assert float(jax.jit(kendall_tau)(a, b)) == 1.0
        a2 = jnp.array([-jnp.inf, 1.0, 2.0, jnp.inf], dtype=jnp.float32)
        assert float(kendall_tau(a2, b)) == 1.0
        assert bool(
            jnp.isnan(
                kendall_tau(
                    jnp.array([1.0, jnp.nan, 3.0], dtype=jnp.float32),
                    jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32),
                )
            )
        )

    @pytest.mark.parametrize("weight_scale", [2.0**-100, 2.0**-30, 2.0**30, 2.0**100])
    def test_weighted_spearman_is_weight_scale_invariant(self, weight_scale: float) -> None:
        """Weighted spearman_rank_correlation is bit-exact under power-of-two weight rescaling."""
        rng = np.random.default_rng(1597)
        a = jnp.asarray(rng.standard_normal(32).astype(np.float32))
        b = jnp.asarray((0.6 * np.asarray(a) + 0.5 * rng.standard_normal(32)).astype(np.float32))
        w_base = jnp.asarray(rng.uniform(0.5, 2.5, size=32).astype(np.float32))
        ref = float(spearman_rank_correlation(a, b, weights=w_base))
        w_scaled = w_base * jnp.float32(weight_scale)
        got = float(spearman_rank_correlation(a, b, weights=w_scaled))
        assert got == ref

    def test_concordance_mean_difference_large_offset_n4097(self) -> None:
        """Direct mean(a/s - b/s) stays accurate at offset 1e6 with n=4097 and differing means."""

        def _on_grid(x: np.ndarray) -> np.ndarray:
            return (np.round(x * 16.0) / 16.0).astype(np.float32)

        rng = np.random.default_rng(1598)
        n = 4097
        raw_t = rng.standard_normal(n)
        p = _on_grid(0.85 * raw_t + 0.35 * rng.standard_normal(n) + 1.0)
        t = _on_grid(raw_t)
        offset = np.float32(1e6)
        p_off = p + offset
        t_off = t + offset
        assert np.array_equal(p_off.astype(np.float64) - 1e6, p)
        assert np.array_equal(t_off.astype(np.float64) - 1e6, t)
        with jax.enable_x64(True):
            p64 = jnp.asarray(p, dtype=jnp.float64)
            t64 = jnp.asarray(t, dtype=jnp.float64)
            w64 = jnp.ones_like(p64)
            ref64 = float(_f64_concordance(p64, t64, w64))
            cond = float(mixed_condition_number(lambda a, b: _f64_concordance(a, b, w64), p64, t64))
        got = concordance_correlation(jnp.asarray(p_off), jnp.asarray(t_off))
        assert_forward_error(
            got,
            np.float64(ref64),
            condition=max(cond, 1.0),
            what="concordance offset=1e6 n=4097",
        )

    def test_jacfwd_and_hessian_match_float64_reference(self) -> None:
        """Forward-mode Jacobians and Hessians match float64 closed forms at scale 1e-6."""
        rng = np.random.default_rng(1599)
        t_np = rng.standard_normal(8).astype(np.float32)
        p_np = (0.7 * t_np + 0.4 * rng.standard_normal(8)).astype(np.float32)
        scale = np.float32(1e-6)
        p_s = jnp.asarray((p_np * scale).astype(np.float32))
        t_s = jnp.asarray((t_np * scale).astype(np.float32))
        for name, fn, f64_fn in (
            ("pearson", pearson_correlation, lambda a, b: _f64_pearson(a, b, jnp.ones_like(a))),
            ("r_squared", r_squared, lambda a, b: _f64_r_squared(a, b, jnp.ones_like(a))),
            (
                "explained_variance",
                explained_variance,
                lambda a, b: _f64_explained_variance(a, b, jnp.ones_like(a)),
            ),
            (
                "concordance",
                concordance_correlation,
                lambda a, b: _f64_concordance(a, b, jnp.ones_like(a)),
            ),
            ("cosine_distance", cosine_distance, _f64_cosine_distance),
        ):
            with jax.enable_x64(True):
                p64 = jnp.asarray(np.asarray(p_s), dtype=jnp.float64)
                t64 = jnp.asarray(np.asarray(t_s), dtype=jnp.float64)
                jf64 = jax.jacfwd(f64_fn, argnums=0)
                h64 = jax.hessian(f64_fn, argnums=0)
                ref_j = np.asarray(jf64(p64, t64), dtype=np.float64)
                ref_h = np.asarray(h64(p64, t64), dtype=np.float64)
                cond_j = float(mixed_condition_number(jf64, p64, t64))
                cond_h = float(mixed_condition_number(h64, p64, t64))
            got_j = jax.jit(jax.jacfwd(fn, argnums=0))(p_s, t_s)
            got_h = jax.jit(jax.hessian(fn, argnums=0))(p_s, t_s)
            assert_forward_error(got_j, ref_j, condition=max(cond_j, 1.0), what=f"jacfwd({name})")
            assert_forward_error(got_h, ref_h, condition=max(cond_h, 1.0), what=f"hessian({name})")


# ---------------------------------------------------------------------------
# Exact rational / high-precision Decimal references for #164 (8 ratio metrics)
# ---------------------------------------------------------------------------


def _frac_to_dec(q: Fraction, ctx: decimal.Context) -> decimal.Decimal:
    return ctx.divide(decimal.Decimal(q.numerator), decimal.Decimal(q.denominator))


def _exact_euclidean_matrix(
    a: np.ndarray, b: np.ndarray, ctx: decimal.Context
) -> list[list[decimal.Decimal]]:
    fa = [[Fraction(float(v)) for v in row] for row in np.asarray(a, dtype=np.float32)]
    fb = [[Fraction(float(v)) for v in row] for row in np.asarray(b, dtype=np.float32)]
    out: list[list[decimal.Decimal]] = []
    for ra in fa:
        row_d: list[decimal.Decimal] = []
        for rb in fb:
            sq = sum(((x - y) * (x - y) for x, y in zip(ra, rb, strict=True)), Fraction(0))
            row_d.append(ctx.sqrt(_frac_to_dec(sq, ctx)))
        out.append(row_d)
    return out


def _exact_silhouette(features: np.ndarray, labels: np.ndarray) -> float:
    ctx = decimal.Context(prec=50)
    dists = _exact_euclidean_matrix(features, features, ctx)
    lbl = np.asarray(labels, dtype=np.int64)
    n = len(lbl)
    clusters = sorted(set(lbl.tolist()))
    total = decimal.Decimal(0)
    for i in range(n):
        ci = int(lbl[i])
        own_idx = [j for j in range(n) if int(lbl[j]) == ci and j != i]
        if not own_idx:
            continue
        a_i = sum((dists[i][j] for j in own_idx), decimal.Decimal(0)) / decimal.Decimal(
            len(own_idx)
        )
        b_i: decimal.Decimal | None = None
        for c in clusters:
            if c == ci:
                continue
            other_idx = [j for j in range(n) if int(lbl[j]) == c]
            mean_d = sum((dists[i][j] for j in other_idx), decimal.Decimal(0)) / decimal.Decimal(
                len(other_idx)
            )
            if b_i is None or mean_d < b_i:
                b_i = mean_d
        assert b_i is not None
        spread = max(a_i, b_i)
        if spread > 0:
            total = ctx.add(total, ctx.divide(ctx.subtract(b_i, a_i), spread))
    return float(ctx.divide(total, decimal.Decimal(n)))


def _exact_calinski_harabasz(features: np.ndarray, labels: np.ndarray) -> float:
    f = [[Fraction(float(v)) for v in row] for row in np.asarray(features, dtype=np.float32)]
    lbl = np.asarray(labels, dtype=np.int64)
    n, d = len(f), len(f[0])
    clusters = sorted(set(lbl.tolist()))
    k = len(clusters)
    global_mean = [sum((f[i][j] for i in range(n)), Fraction(0)) / n for j in range(d)]
    between = Fraction(0)
    within = Fraction(0)
    for c in clusters:
        idx = [i for i in range(n) if int(lbl[i]) == c]
        nc = len(idx)
        centroid = [sum((f[i][j] for i in idx), Fraction(0)) / nc for j in range(d)]
        between += nc * sum(((centroid[j] - global_mean[j]) ** 2 for j in range(d)), Fraction(0))
        for i in idx:
            within += sum(((f[i][j] - centroid[j]) ** 2 for j in range(d)), Fraction(0))
    if within == 0:
        return 1.0
    return float(between * (n - k) / (within * (k - 1)))


def _exact_davies_bouldin(features: np.ndarray, labels: np.ndarray) -> float:
    ctx = decimal.Context(prec=50)
    f = [[Fraction(float(v)) for v in row] for row in np.asarray(features, dtype=np.float32)]
    lbl = np.asarray(labels, dtype=np.int64)
    n, d = len(f), len(f[0])
    clusters = sorted(set(lbl.tolist()))
    centroids: list[list[Fraction]] = []
    spreads: list[decimal.Decimal] = []
    for c in clusters:
        idx = [i for i in range(n) if int(lbl[i]) == c]
        nc = len(idx)
        centroid = [sum((f[i][j] for i in idx), Fraction(0)) / nc for j in range(d)]
        centroids.append(centroid)
        s_sum = decimal.Decimal(0)
        for i in idx:
            sq = sum(((f[i][j] - centroid[j]) ** 2 for j in range(d)), Fraction(0))
            s_sum = ctx.add(s_sum, ctx.sqrt(_frac_to_dec(sq, ctx)))
        spreads.append(ctx.divide(s_sum, decimal.Decimal(nc)))
    k = len(clusters)
    worst_sum = decimal.Decimal(0)
    for i in range(k):
        best = decimal.Decimal(0)
        for j in range(k):
            if i == j:
                continue
            sq = sum(((centroids[i][m] - centroids[j][m]) ** 2 for m in range(d)), Fraction(0))
            sep = ctx.sqrt(_frac_to_dec(sq, ctx))
            if sep > 0:
                ratio = ctx.divide(ctx.add(spreads[i], spreads[j]), sep)
                best = max(best, ratio)
        worst_sum = ctx.add(worst_sum, best)
    return float(ctx.divide(worst_sum, decimal.Decimal(k)))


def _exact_manifold_coverage(queries: np.ndarray, manifold: np.ndarray, k: int) -> float:
    fq = [[Fraction(float(v)) for v in row] for row in np.asarray(queries, dtype=np.float32)]
    fm = [[Fraction(float(v)) for v in row] for row in np.asarray(manifold, dtype=np.float32)]
    nm = len(fm)
    radii_sq: list[Fraction] = []
    for i in range(nm):
        ds = sorted(
            sum(((fm[i][d] - fm[j][d]) ** 2 for d in range(len(fm[i]))), Fraction(0))
            for j in range(nm)
        )
        radii_sq.append(ds[k])
    covered = 0
    for q in fq:
        best_j = 0
        best_d = sum(((q[d] - fm[0][d]) ** 2 for d in range(len(q))), Fraction(0))
        for j in range(1, nm):
            dj = sum(((q[d] - fm[j][d]) ** 2 for d in range(len(q))), Fraction(0))
            if dj < best_d:
                best_d = dj
                best_j = j
        if best_d <= radii_sq[best_j]:
            covered += 1
    return covered / len(fq)


def _exact_skewness(data: np.ndarray) -> float:
    ctx = decimal.Context(prec=50)
    xs = _fracs(data)
    n = len(xs)
    mean = sum(xs, Fraction(0)) / n
    dx = [x - mean for x in xs]
    m2 = sum((d * d for d in dx), Fraction(0)) / n
    if m2 == 0:
        return float("nan")
    m3 = sum((d * d * d for d in dx), Fraction(0)) / n
    m2_d = _frac_to_dec(m2, ctx)
    m3_d = _frac_to_dec(m3, ctx)
    return float(ctx.divide(m3_d, ctx.multiply(m2_d, ctx.sqrt(m2_d))))


def _exact_seismic_l2_normalized(p: np.ndarray, t: np.ndarray) -> float:
    fp, ft = _fracs(p), _fracs(t)
    den = sum((y * y for y in ft), Fraction(0))
    if den == 0:
        return float("nan")
    num = sum(((x - y) * (x - y) for x, y in zip(fp, ft, strict=True)), Fraction(0))
    return float(num / den)


def _exact_seismic_relative_model(p: np.ndarray, t: np.ndarray) -> float:
    ctx = decimal.Context(prec=50)
    fp, ft = _fracs(p), _fracs(t)
    den = sum((y * y for y in ft), Fraction(0))
    if den == 0:
        return float("nan")
    num = sum(((x - y) * (x - y) for x, y in zip(fp, ft, strict=True)), Fraction(0))
    return float(ctx.sqrt(_frac_to_dec(num / den, ctx)))


def _f64_skewness(x: jax.Array) -> jax.Array:
    v = x.ravel()
    d = v - jnp.mean(v)
    m2 = jnp.mean(d * d)
    m3 = jnp.mean(d * d * d)
    return m3 / (m2 * jnp.sqrt(m2))


def _f64_seismic_l2_norm(p: jax.Array, t: jax.Array) -> jax.Array:
    return jnp.sum((p - t) ** 2) / jnp.sum(t**2)


def _f64_seismic_rel_model(p: jax.Array, t: jax.Array) -> jax.Array:
    return jnp.sqrt(jnp.sum((p - t) ** 2) / jnp.sum(t**2))


def _cluster_fixture() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1640)
    c0 = rng.normal(loc=[-2.0, -1.5, 0.5], scale=0.4, size=(14, 3))
    c1 = rng.normal(loc=[2.5, 1.0, -1.0], scale=0.4, size=(13, 3))
    c2 = rng.normal(loc=[0.0, 3.0, 2.0], scale=0.4, size=(13, 3))
    features = np.vstack([c0, c1, c2]).astype(np.float32)
    labels = np.array([0] * 14 + [1] * 13 + [2] * 13, dtype=np.int32)
    return features, labels


def _manifold_fixture() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1641)
    real = rng.normal(loc=0.0, scale=1.0, size=(24, 4)).astype(np.float32)
    gen = (rng.normal(loc=0.3, scale=1.1, size=(24, 4))).astype(np.float32)
    return real, gen


class TestRemainingRatioMetricsScaleInvariance:
    """Scale, offset, NaN, zero-target, transform, and gradient contracts for #164."""

    @pytest.mark.parametrize("scale", [1e-30, 1e-20, 1e-10, 1.0, 1e10, 1e20, 1e30])
    def test_clustering_metrics_scale_invariance_exact_reference(self, scale: float) -> None:
        """silhouette, calinski_harabasz, and davies_bouldin stay unit-invariant across 1e-30..1e30."""
        features, labels = _cluster_fixture()
        f_s = (features * np.float32(scale)).astype(np.float32)
        f_j = jnp.asarray(f_s)
        l_j = jnp.asarray(labels)

        with jax.enable_x64(True):
            f64 = jnp.asarray(features, dtype=jnp.float64)
            cond_sil = float(
                mixed_condition_number(lambda x: silhouette_score(x, l_j, num_clusters=3), f64)
            )
            cond_ch = float(
                mixed_condition_number(
                    lambda x: calinski_harabasz_score(x, l_j, num_clusters=3), f64
                )
            )
            cond_db = float(
                mixed_condition_number(lambda x: davies_bouldin_score(x, l_j, num_clusters=3), f64)
            )

        assert_forward_error(
            silhouette_score(f_j, l_j),
            np.float64(_exact_silhouette(f_s, labels)),
            condition=max(cond_sil, 1.0),
            what=f"silhouette_score scale={scale}",
        )
        assert_forward_error(
            calinski_harabasz_score(f_j, l_j),
            np.float64(_exact_calinski_harabasz(f_s, labels)),
            condition=max(cond_ch, 1.0),
            what=f"calinski_harabasz_score scale={scale}",
        )
        assert_forward_error(
            davies_bouldin_score(f_j, l_j),
            np.float64(_exact_davies_bouldin(f_s, labels)),
            condition=max(cond_db, 1.0),
            what=f"davies_bouldin_score scale={scale}",
        )

    @pytest.mark.parametrize("scale", [1e-30, 1e-20, 1e-10, 1.0, 1e10, 1e20, 1e30])
    def test_manifold_precision_and_recall_scale_invariance_exact_reference(
        self, scale: float
    ) -> None:
        """manifold_precision and manifold_recall match exact rational coverage across 1e-30..1e30."""
        real, gen = _manifold_fixture()
        r_s = (real * np.float32(scale)).astype(np.float32)
        g_s = (gen * np.float32(scale)).astype(np.float32)
        expected_p = _exact_manifold_coverage(g_s, r_s, k=3)
        expected_r = _exact_manifold_coverage(r_s, g_s, k=3)
        got_p = manifold_precision(jnp.asarray(r_s), jnp.asarray(g_s), k=3)
        got_r = manifold_recall(jnp.asarray(r_s), jnp.asarray(g_s), k=3)
        assert round(float(got_p) * len(g_s)) == round(expected_p * len(g_s))
        assert round(float(got_r) * len(r_s)) == round(expected_r * len(r_s))
        assert_forward_error(
            got_p, np.float64(expected_p), condition=1.0, what=f"manifold_precision scale={scale}"
        )
        assert_forward_error(
            got_r, np.float64(expected_r), condition=1.0, what=f"manifold_recall scale={scale}"
        )

    @pytest.mark.parametrize("scale", [1e-30, 1e-20, 1e-10, 1.0, 1e10, 1e20, 1e30])
    def test_skewness_and_seismic_ratios_scale_invariance_exact_reference(
        self, scale: float
    ) -> None:
        """skewness, seismic_l2_misfit_normalized, and seismic_relative_model_misfit across scales."""
        rng = np.random.default_rng(1642)
        skew_x = rng.gamma(shape=2.0, scale=1.0, size=64).astype(np.float32)
        t_sig = rng.standard_normal(40).astype(np.float32)
        p_sig = (t_sig + 0.5 * rng.standard_normal(40)).astype(np.float32)

        x_s = (skew_x * np.float32(scale)).astype(np.float32)
        p_s = (p_sig * np.float32(scale)).astype(np.float32)
        t_s = (t_sig * np.float32(scale)).astype(np.float32)

        with jax.enable_x64(True):
            cond_skew = float(
                mixed_condition_number(_f64_skewness, jnp.asarray(skew_x, dtype=jnp.float64))
            )
            cond_l2 = float(
                mixed_condition_number(
                    _f64_seismic_l2_norm,
                    jnp.asarray(p_sig, dtype=jnp.float64),
                    jnp.asarray(t_sig, dtype=jnp.float64),
                )
            )
            cond_rel = float(
                mixed_condition_number(
                    _f64_seismic_rel_model,
                    jnp.asarray(p_sig, dtype=jnp.float64),
                    jnp.asarray(t_sig, dtype=jnp.float64),
                )
            )

        assert_forward_error(
            skewness(jnp.asarray(x_s)),
            np.float64(_exact_skewness(x_s)),
            condition=max(cond_skew, 1.0),
            what=f"skewness scale={scale}",
        )
        assert_forward_error(
            seismic_l2_misfit_normalized(jnp.asarray(p_s), jnp.asarray(t_s)),
            np.float64(_exact_seismic_l2_normalized(p_s, t_s)),
            condition=max(cond_l2, 1.0),
            what=f"seismic_l2_misfit_normalized scale={scale}",
        )
        assert_forward_error(
            seismic_relative_model_misfit(jnp.asarray(p_s), jnp.asarray(t_s)),
            np.float64(_exact_seismic_relative_model(p_s, t_s)),
            condition=max(cond_rel, 1.0),
            what=f"seismic_relative_model_misfit scale={scale}",
        )

    @pytest.mark.parametrize("offset", [1e2, 1e3, 1e4, 1e5, 1e6])
    def test_skewness_large_offset_matches_exact_reference(self, offset: float) -> None:
        """skewness stays accurate under offsets 1e2..1e6 on a 257-element gamma sample."""
        rng = np.random.default_rng(1643)
        base = rng.gamma(shape=2.0, scale=1.0, size=257).astype(np.float32)
        shifted = (base + np.float32(offset)).astype(np.float32)
        exact = _exact_skewness(shifted)
        with jax.enable_x64(True):
            # Condition number of the centred sample's skewness (evaluating at the offset
            # input inflates kappa by O(offset) from input-perturbation sensitivity and would
            # mask the one-pass centring error on the exact float32 array).
            shifted_f64 = jnp.asarray(shifted, dtype=jnp.float64)
            cond = float(mixed_condition_number(_f64_skewness, shifted_f64 - jnp.mean(shifted_f64)))
        assert_forward_error(
            skewness(jnp.asarray(shifted)),
            np.float64(exact),
            condition=max(cond, 1.0),
            what=f"skewness offset={offset}",
        )

    @pytest.mark.parametrize("value", [0.1, 0.9, 3.0])
    def test_skewness_constant_returns_nan_with_zero_gradient(self, value: float) -> None:
        """Constant samples (including 0.1 and 0.9 whose mean rounds) return NaN with zero grad."""
        x = jnp.full((100,), value, dtype=jnp.float32)
        val = skewness(x)
        grad = jax.grad(skewness)(x)
        assert math.isnan(float(val))
        assert bool(jnp.all(grad == 0.0))

    def test_seismic_ratios_return_nan_for_zero_target(self) -> None:
        """Zero target returns NaN (not 0.0) for both seismic ratio metrics."""
        pred = jnp.ones((16,), dtype=jnp.float32)
        zeros = jnp.zeros((16,), dtype=jnp.float32)
        assert math.isnan(float(seismic_l2_misfit_normalized(pred, zeros)))
        assert math.isnan(float(seismic_relative_model_misfit(pred, zeros)))
        assert math.isnan(float(seismic_l2_misfit_normalized(zeros, zeros)))
        assert math.isnan(float(seismic_relative_model_misfit(zeros, zeros)))

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_all_remaining_ratio_metrics_return_nan_on_nonfinite_input(self, bad: float) -> None:
        """A single NaN or Inf produces NaN across all 8 #164 metrics plus density-weighted P/R."""
        features, labels = _cluster_fixture()
        f_bad = features.copy()
        f_bad[0, 0] = bad
        l_j = jnp.asarray(labels)
        assert math.isnan(float(silhouette_score(jnp.asarray(f_bad), l_j)))
        assert math.isnan(float(calinski_harabasz_score(jnp.asarray(f_bad), l_j)))
        assert math.isnan(float(davies_bouldin_score(jnp.asarray(f_bad), l_j)))

        real, gen = _manifold_fixture()
        r_bad = real.copy()
        r_bad[0, 0] = bad
        g_bad = gen.copy()
        g_bad[0, 0] = bad
        for a, b in ((r_bad, gen), (real, g_bad)):
            ja, jb = jnp.asarray(a), jnp.asarray(b)
            assert math.isnan(float(manifold_precision(ja, jb, k=3)))
            assert math.isnan(float(manifold_recall(ja, jb, k=3)))
            assert math.isnan(float(density_weighted_precision(ja, jb, k=3)))
            assert math.isnan(float(density_weighted_recall(ja, jb, k=3)))

        x_bad = jnp.array([bad, 1.0, 2.0, 4.0, 8.0], dtype=jnp.float32)
        assert math.isnan(float(skewness(x_bad)))

        p_ok = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
        t_ok = jnp.array([1.5, 2.5, 3.5, 4.5], dtype=jnp.float32)
        p_bad = p_ok.at[0].set(bad)
        t_bad = t_ok.at[0].set(bad)
        assert math.isnan(float(seismic_l2_misfit_normalized(p_ok, t_bad)))
        assert math.isnan(float(seismic_relative_model_misfit(p_ok, t_bad)))
        if math.isnan(bad):
            assert math.isnan(float(seismic_l2_misfit_normalized(p_bad, t_ok)))
            assert math.isnan(float(seismic_relative_model_misfit(p_bad, t_ok)))
        else:
            # Infinite prediction against a finite non-zero target has infinite relative error.
            assert math.isinf(float(seismic_l2_misfit_normalized(p_bad, t_ok)))
            assert float(seismic_l2_misfit_normalized(p_bad, t_ok)) > 0.0
            assert math.isinf(float(seismic_relative_model_misfit(p_bad, t_ok)))
            assert float(seismic_relative_model_misfit(p_bad, t_ok)) > 0.0

    @pytest.mark.parametrize("scale", [1e-20, 1.0, 1e20])
    def test_differentiable_ratio_metrics_gradients_match_float64(self, scale: float) -> None:
        """Gradients of clustering, skewness, and seismic ratio metrics match float64 closed forms."""
        features, labels = _cluster_fixture()
        f_s = jnp.asarray((features * np.float32(scale)).astype(np.float32))
        l_j = jnp.asarray(labels)

        rng = np.random.default_rng(1644)
        skew_x = jnp.asarray((rng.gamma(2.0, 1.0, size=32) * scale).astype(np.float32))
        t_sig = jnp.asarray((rng.standard_normal(32) * scale).astype(np.float32))
        p_sig = jnp.asarray(
            ((np.asarray(t_sig) / scale + 0.5 * rng.standard_normal(32)) * scale).astype(np.float32)
        )

        # Clustering gradients (scale^-1 relationship: check against float64 at same scaled input).
        for name, fn in (
            ("silhouette", lambda x: silhouette_score(x, l_j, num_clusters=3)),
            ("calinski_harabasz", lambda x: calinski_harabasz_score(x, l_j, num_clusters=3)),
            ("davies_bouldin", lambda x: davies_bouldin_score(x, l_j, num_clusters=3)),
        ):
            with jax.enable_x64(True):
                f64 = jnp.asarray(np.asarray(f_s), dtype=jnp.float64)
                ref_g = np.asarray(jax.grad(fn)(f64), dtype=np.float64)
                cond_g = float(mixed_condition_number(jax.grad(fn), f64))
            got_g = jax.jit(jax.grad(fn))(f_s)
            assert_forward_error(
                got_g, ref_g, condition=max(cond_g, 1.0), what=f"grad({name}) scale={scale}"
            )

        with jax.enable_x64(True):
            x64 = jnp.asarray(np.asarray(skew_x), dtype=jnp.float64)
            ref_sk = np.asarray(jax.grad(_f64_skewness)(x64), dtype=np.float64)
            cond_sk = float(mixed_condition_number(jax.grad(_f64_skewness), x64))
        assert_forward_error(
            jax.jit(jax.grad(skewness))(skew_x),
            ref_sk,
            condition=max(cond_sk, 1.0),
            what=f"grad(skewness) scale={scale}",
        )

        for name, fn, f64_fn in (
            ("seismic_l2_norm", seismic_l2_misfit_normalized, _f64_seismic_l2_norm),
            ("seismic_rel_model", seismic_relative_model_misfit, _f64_seismic_rel_model),
        ):
            with jax.enable_x64(True):
                p64 = jnp.asarray(np.asarray(p_sig), dtype=jnp.float64)
                t64 = jnp.asarray(np.asarray(t_sig), dtype=jnp.float64)
                ref_gp = np.asarray(jax.grad(f64_fn, argnums=0)(p64, t64), dtype=np.float64)
                cond_gp = float(mixed_condition_number(jax.grad(f64_fn, argnums=0), p64, t64))
            assert_forward_error(
                jax.jit(jax.grad(fn, argnums=0))(p_sig, t_sig),
                ref_gp,
                condition=max(cond_gp, 1.0),
                what=f"grad({name}) scale={scale}",
            )

    def test_remaining_ratio_metrics_jit_and_vmap(self) -> None:
        """All 8 #164 metrics match eager outputs under jit and vmap."""
        features, labels = _cluster_fixture()
        f_batch = jnp.stack([jnp.asarray(features), jnp.asarray(features * np.float32(1e-20))])
        l_batch = jnp.stack([jnp.asarray(labels), jnp.asarray(labels)])
        for fn in (silhouette_score, calinski_harabasz_score, davies_bouldin_score):
            wrapped = lambda x, y, f=fn: f(x, y, num_clusters=3)  # noqa: E731
            vm = jax.jit(jax.vmap(wrapped))(f_batch, l_batch)
            for i in range(2):
                assert float(vm[i]) == pytest.approx(
                    float(wrapped(f_batch[i], l_batch[i])), rel=1e-6
                )

        real, gen = _manifold_fixture()
        r_batch = jnp.stack([jnp.asarray(real), jnp.asarray(real * np.float32(1e20))])
        g_batch = jnp.stack([jnp.asarray(gen), jnp.asarray(gen * np.float32(1e20))])
        for fn in (manifold_precision, manifold_recall):
            wrapped = lambda a, b, f=fn: f(a, b, k=3)  # noqa: E731
            vm = jax.jit(jax.vmap(wrapped))(r_batch, g_batch)
            for i in range(2):
                assert float(vm[i]) == float(wrapped(r_batch[i], g_batch[i]))

        rng = np.random.default_rng(1645)
        x_b = jnp.asarray(rng.gamma(2.0, 1.0, size=(2, 32)).astype(np.float32))
        sk_vm = jax.jit(jax.vmap(skewness))(x_b)
        for i in range(2):
            assert float(sk_vm[i]) == pytest.approx(float(skewness(x_b[i])), rel=1e-6)

        p_b = jnp.asarray(rng.standard_normal((2, 32)).astype(np.float32))
        t_b = jnp.asarray(rng.standard_normal((2, 32)).astype(np.float32))
        for fn in (seismic_l2_misfit_normalized, seismic_relative_model_misfit):
            vm = jax.jit(jax.vmap(fn))(p_b, t_b)
            for i in range(2):
                assert float(vm[i]) == pytest.approx(float(fn(p_b[i], t_b[i])), rel=1e-6)

    @pytest.mark.parametrize("offset", [1e2, 1e3, 1e4, 1e5, 1e6])
    def test_clustering_scores_large_offset_exact_reference(self, offset: float) -> None:
        """calinski_harabasz_score and davies_bouldin_score stay accurate under offsets 1e2..1e6."""
        features, labels = _cluster_fixture()
        # Snap to a 1/16 dyadic grid so adding integer offsets 1e2..1e6 is exact in float32.
        grid = (np.round(features * 16.0) / 16.0).astype(np.float32)
        shifted = (grid + np.float32(offset)).astype(np.float32)
        l_j = jnp.asarray(labels)
        with jax.enable_x64(True):
            g64 = jnp.asarray(grid, dtype=jnp.float64)
            cond_ch = float(
                mixed_condition_number(
                    lambda x: calinski_harabasz_score(x, l_j, num_clusters=3), g64
                )
            )
            cond_db = float(
                mixed_condition_number(lambda x: davies_bouldin_score(x, l_j, num_clusters=3), g64)
            )
        assert_forward_error(
            calinski_harabasz_score(jnp.asarray(shifted), l_j),
            np.float64(_exact_calinski_harabasz(shifted, labels)),
            condition=max(cond_ch, 1.0),
            what=f"calinski_harabasz_score offset={offset}",
        )
        assert_forward_error(
            davies_bouldin_score(jnp.asarray(shifted), l_j),
            np.float64(_exact_davies_bouldin(shifted, labels)),
            condition=max(cond_db, 1.0),
            what=f"davies_bouldin_score offset={offset}",
        )

    def test_clustering_scores_gradients_at_offset_1e6_match_unshifted_float64(self) -> None:
        """Gradients of calinski_harabasz_score and davies_bouldin_score stay accurate at offset 1e6."""
        features, labels = _cluster_fixture()
        grid = (np.round(features * 16.0) / 16.0).astype(np.float32)
        shifted = jnp.asarray((grid + np.float32(1e6)).astype(np.float32))
        l_j = jnp.asarray(labels)
        for name, fn in (
            ("calinski_harabasz", lambda x: calinski_harabasz_score(x, l_j, num_clusters=3)),
            ("davies_bouldin", lambda x: davies_bouldin_score(x, l_j, num_clusters=3)),
        ):
            with jax.enable_x64(True):
                g64 = jnp.asarray(grid, dtype=jnp.float64)
                ref_g = np.asarray(jax.grad(fn)(g64), dtype=np.float64)
                cond_g = float(mixed_condition_number(jax.grad(fn), g64))
            got_g = jax.jit(jax.grad(fn))(shifted)
            assert_forward_error(
                got_g, ref_g, condition=max(cond_g, 1.0), what=f"grad({name}) offset=1e6"
            )

    @pytest.mark.parametrize("value", [0.1, 0.9])
    def test_clustering_metrics_constant_features(self, value: float) -> None:
        """Constant features 0.1 and 0.9 return documented degenerate values for all 3 metrics."""
        _, labels = _cluster_fixture()
        const = jnp.full((len(labels), 3), value, dtype=jnp.float32)
        l_j = jnp.asarray(labels)
        assert float(silhouette_score(const, l_j)) == 0.0
        assert float(calinski_harabasz_score(const, l_j)) == 1.0
        assert float(davies_bouldin_score(const, l_j)) == 0.0

    def test_density_weighted_precision_and_recall_gradients_match_central_difference(self) -> None:
        """Gradients of density_weighted_precision and density_weighted_recall match float64 FD."""
        real, gen = _manifold_fixture()
        r_j, g_j = jnp.asarray(real), jnp.asarray(gen)
        step = 1e-6

        def _central_diff(
            fn: Callable[[jax.Array, jax.Array], jax.Array], argnum: int
        ) -> np.ndarray:
            with jax.enable_x64(True):
                r64 = jnp.asarray(real, dtype=jnp.float64)
                g64 = jnp.asarray(gen, dtype=jnp.float64)
                target = np.asarray(r64 if argnum == 0 else g64, dtype=np.float64)
                fd = np.zeros_like(target)
                for idx in np.ndindex(target.shape):
                    delta = np.zeros_like(target)
                    delta[idx] = step
                    if argnum == 0:
                        hi = float(fn(jnp.asarray(target + delta), g64))
                        lo = float(fn(jnp.asarray(target - delta), g64))
                    else:
                        hi = float(fn(r64, jnp.asarray(target + delta)))
                        lo = float(fn(r64, jnp.asarray(target - delta)))
                    fd[idx] = (hi - lo) / (2.0 * step)
                return fd

        for name, fn in (
            ("density_weighted_precision", lambda a, b: density_weighted_precision(a, b, k=3)),
            ("density_weighted_recall", lambda a, b: density_weighted_recall(a, b, k=3)),
        ):
            for argnum in (0, 1):
                got_g = jax.jit(jax.grad(fn, argnums=argnum))(r_j, g_j)
                assert bool(jnp.all(jnp.isfinite(got_g))), f"grad({name}, arg={argnum}) non-finite"
                ref_fd = _central_diff(fn, argnum)
                if np.all(ref_fd == 0.0):
                    assert bool(jnp.all(got_g == 0.0))
                else:
                    with jax.enable_x64(True):
                        r64 = jnp.asarray(real, dtype=jnp.float64)
                        g64 = jnp.asarray(gen, dtype=jnp.float64)
                        cond = float(mixed_condition_number(jax.grad(fn, argnums=argnum), r64, g64))
                    assert_forward_error(
                        got_g,
                        ref_fd,
                        condition=max(cond, 1.0),
                        what=f"grad({name}, arg={argnum})",
                    )

    @pytest.mark.parametrize("scale", [1e-30, 1e-20, 1e-10, 1.0, 1e10, 1e20, 1e30])
    def test_manifold_radii_scale_invariance_exact_reference(self, scale: float) -> None:
        """manifold_radii stays representable and matches exact Decimal k-NN radii across scales."""
        real, _ = _manifold_fixture()
        r_s = (real * np.float32(scale)).astype(np.float32)
        ctx = decimal.Context(prec=50)
        fr = [[Fraction(float(v)) for v in row] for row in r_s]
        n = len(fr)
        d = len(fr[0])
        exact = np.empty((n,), dtype=np.float64)
        for i in range(n):
            ds = sorted(
                sum(((fr[i][m] - fr[j][m]) ** 2 for m in range(d)), Fraction(0)) for j in range(n)
            )
            exact[i] = float(ctx.sqrt(_frac_to_dec(ds[3], ctx)))
        with jax.enable_x64(True):
            r64 = jnp.asarray(real, dtype=jnp.float64)
            cond = float(mixed_condition_number(lambda x: manifold_radii(x, k=3), r64))
        got = manifold_radii(jnp.asarray(r_s), k=3)
        assert_forward_error(
            got, exact, condition=max(cond, 1.0), what=f"manifold_radii scale={scale}"
        )
