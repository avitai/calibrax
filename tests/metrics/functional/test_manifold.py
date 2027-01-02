"""Tests for manifold and non-Euclidean distance metrics."""

from __future__ import annotations

import functools
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.core import ShapedArray
from jax.extend.core import Jaxpr, jaxprs_in_params
from jax.test_util import check_grads
from scipy.linalg import subspace_angles
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from calibrax.metrics.functional.distance import lorentz_distance
from calibrax.metrics.functional.generative import frechet_distance
from calibrax.metrics.functional.manifold import (
    grassmann_distance,
    RANK_DEFICIENT_CHOICES,
    RankDeficient,
    spd_affine_invariant_distance,
    spd_log_euclidean_distance,
    stiefel_distance,
    ultrahyperbolic_distance,
)


# --- SPD matrix helpers ---


def _make_spd(n: int, seed: int = 0) -> jnp.ndarray:
    """Create a random SPD matrix."""
    # Use deterministic values for reproducibility
    a = jnp.eye(n) + 0.1 * seed * jnp.ones((n, n))
    return a @ a.T + 0.1 * jnp.eye(n)


class TestSPDAffineInvariantDistance:
    """Tests for spd_affine_invariant_distance."""

    def test_identical_matrices(self) -> None:
        """Distance between identical SPD matrices is 0."""
        a = jnp.eye(3) * 2.0
        result = spd_affine_invariant_distance(a, a)
        assert result == pytest.approx(0.0, abs=1e-4)

    def test_known_value(self) -> None:
        """2x2 diagonal SPD matrices with known distance."""
        # For diagonal A=diag(a1,a2), B=diag(b1,b2):
        # d = sqrt(log(b1/a1)^2 + log(b2/a2)^2)
        a = jnp.diag(jnp.array([1.0, 4.0]))
        b = jnp.diag(jnp.array([4.0, 1.0]))
        expected = jnp.sqrt(jnp.log(4.0) ** 2 + jnp.log(0.25) ** 2)
        result = spd_affine_invariant_distance(a, b)
        assert result == pytest.approx(float(expected), abs=1e-4)

    def test_symmetric(self) -> None:
        """d(A, B) = d(B, A)."""
        a = jnp.diag(jnp.array([1.0, 2.0, 3.0]))
        b = jnp.diag(jnp.array([2.0, 1.0, 4.0]))
        assert spd_affine_invariant_distance(a, b) == pytest.approx(
            spd_affine_invariant_distance(b, a), abs=1e-4
        )

    def test_affine_invariant(self) -> None:
        """d(A, B) = d(MAM^T, MBM^T) for invertible M."""
        a = jnp.diag(jnp.array([1.0, 3.0]))
        b = jnp.diag(jnp.array([2.0, 5.0]))
        m = jnp.array([[2.0, 1.0], [0.5, 1.5]])
        a_t = m @ a @ m.T
        b_t = m @ b @ m.T
        d_orig = spd_affine_invariant_distance(a, b)
        d_transformed = spd_affine_invariant_distance(a_t, b_t)
        assert d_orig == pytest.approx(d_transformed, abs=1e-3)

    def test_triangle_inequality(self) -> None:
        """d(A, C) <= d(A, B) + d(B, C)."""
        a = jnp.diag(jnp.array([1.0, 2.0]))
        b = jnp.diag(jnp.array([2.0, 3.0]))
        c = jnp.diag(jnp.array([4.0, 1.0]))
        d_ac = spd_affine_invariant_distance(a, c)
        d_ab = spd_affine_invariant_distance(a, b)
        d_bc = spd_affine_invariant_distance(b, c)
        assert d_ac <= d_ab + d_bc + 1e-5

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array."""
        a = jnp.eye(2)
        result = spd_affine_invariant_distance(a, a)
        assert isinstance(result, jax.Array)


class TestSPDLogEuclideanDistance:
    """Tests for spd_log_euclidean_distance."""

    def test_identical_matrices(self) -> None:
        """Distance between identical SPD matrices is 0."""
        a = jnp.eye(3) * 2.0
        result = spd_log_euclidean_distance(a, a)
        assert result == pytest.approx(0.0, abs=1e-4)

    def test_known_value(self) -> None:
        """Diagonal SPD: d = ||log(A) - log(B)||_F."""
        a = jnp.diag(jnp.array([1.0, 4.0]))
        b = jnp.diag(jnp.array([2.0, 2.0]))
        # log(A) = diag(0, log4), log(B) = diag(log2, log2)
        # diff = diag(-log2, log4-log2) = diag(-log2, log2)
        # ||diff||_F = sqrt(2*log2^2) = log2 * sqrt(2)
        expected = float(jnp.log(2.0) * jnp.sqrt(2.0))
        result = spd_log_euclidean_distance(a, b)
        assert result == pytest.approx(expected, abs=1e-4)

    def test_symmetric(self) -> None:
        """d(A, B) = d(B, A)."""
        a = jnp.diag(jnp.array([1.0, 2.0, 3.0]))
        b = jnp.diag(jnp.array([2.0, 1.0, 4.0]))
        assert spd_log_euclidean_distance(a, b) == pytest.approx(
            spd_log_euclidean_distance(b, a), abs=1e-4
        )

    def test_not_affine_invariant(self) -> None:
        """Log-Euclidean is NOT affine-invariant in general."""
        a = jnp.diag(jnp.array([1.0, 10.0, 0.5]))
        b = jnp.diag(jnp.array([5.0, 2.0, 3.0]))
        m = jnp.array(
            [
                [3.0, 1.0, 0.5],
                [0.5, 2.0, 0.3],
                [0.2, 0.1, 1.5],
            ]
        )
        a_t = m @ a @ m.T
        b_t = m @ b @ m.T
        d_orig = spd_log_euclidean_distance(a, b)
        d_transformed = spd_log_euclidean_distance(a_t, b_t)
        # These should differ (not affine-invariant)
        assert abs(d_orig - d_transformed) > 0.1

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array."""
        a = jnp.eye(2)
        result = spd_log_euclidean_distance(a, a)
        assert isinstance(result, jax.Array)


class TestGrassmannDistance:
    """Tests for grassmann_distance."""

    def test_identical_subspaces(self) -> None:
        """Distance between identical subspaces is 0."""
        u = jnp.eye(3, 2)  # First 2 columns of identity
        assert float(grassmann_distance(u, u)) == 0.0

    def test_orthogonal_subspaces(self) -> None:
        """Orthogonal 1D subspaces have distance pi/2."""
        u = jnp.array([[1.0], [0.0]])
        v = jnp.array([[0.0], [1.0]])
        result = grassmann_distance(u, v)
        assert result == pytest.approx(jnp.pi / 2, abs=1e-4)

    def test_known_principal_angles(self) -> None:
        """Known angle between 1D subspaces."""
        angle = jnp.pi / 4  # 45 degrees
        u = jnp.array([[1.0], [0.0]])
        v = jnp.array([[jnp.cos(angle)], [jnp.sin(angle)]])
        result = grassmann_distance(u, v)
        assert result == pytest.approx(float(angle), abs=1e-4)

    def test_symmetric(self) -> None:
        """d(U, V) = d(V, U)."""
        u = jnp.eye(3, 2)
        v = jnp.array(
            [
                [0.0, 1.0],
                [1.0, 0.0],
                [0.0, 0.0],
            ]
        )
        assert grassmann_distance(u, v) == pytest.approx(grassmann_distance(v, u), abs=1e-4)

    def test_basis_independent(self) -> None:
        """Same subspace with different basis gives ~0."""
        u = jnp.eye(3, 2)  # span{e1, e2}
        # Rotate basis within the subspace
        c, s = jnp.cos(0.3), jnp.sin(0.3)
        rot = jnp.array([[c, -s], [s, c], [0.0, 0.0]])
        result = grassmann_distance(u, rot)
        assert result == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.parametrize("tilt", [1e-4, 0.3, 1.2])
    def test_matches_scipy_principal_angles(self, tilt: float) -> None:
        """Knyazev and Argentati's angles, as scipy.linalg.subspace_angles computes them."""
        rng = np.random.default_rng(3)
        u = np.linalg.qr(rng.normal(size=(6, 3)))[0]
        step = np.linalg.qr(rng.normal(size=(6, 3)))[0]
        v = np.linalg.qr(u + tilt * step)[0]

        expected = np.linalg.norm(subspace_angles(u, v))
        assert float(grassmann_distance(u, v)) == pytest.approx(expected, rel=1e-3, abs=1e-6)

    @pytest.mark.parametrize("same", [True, False])
    def test_gradient_is_finite_under_jit(self, same: bool) -> None:
        rng = np.random.default_rng(4)
        u = jnp.asarray(np.linalg.qr(rng.normal(size=(5, 2)))[0], jnp.float32)
        v = u if same else jnp.asarray(np.linalg.qr(rng.normal(size=(5, 2)))[0], jnp.float32)

        gradient = jax.jit(jax.grad(grassmann_distance))(u, v)

        assert bool(jnp.all(jnp.isfinite(gradient)))

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array."""
        u = jnp.eye(3, 2)
        result = grassmann_distance(u, u)
        assert isinstance(result, jax.Array)

    @pytest.mark.parametrize("scale", [3.0, 0.5])
    def test_any_basis_of_the_subspace_gives_its_distance(self, scale: float) -> None:
        """Each input is orthonormalised first (Bjorck and Golub; scipy's ``subspace_angles``).

        A scaled or non-orthonormal basis spans the same subspace, so it gives the same distance
        in either argument order. The tolerance is the one the scipy comparison above uses.
        """
        rng = np.random.default_rng(0)
        u = np.linalg.qr(rng.normal(size=(5, 2)))[0]
        w = np.linalg.qr(rng.normal(size=(5, 2)))[0]
        skewed = w @ np.array([[1.0, 0.7], [0.0, 2.0]])
        expected = float(np.linalg.norm(subspace_angles(u, w)))
        for basis in (scale * w, skewed):
            assert float(grassmann_distance(u, basis)) == pytest.approx(
                expected, rel=1e-3, abs=1e-6
            )
            assert float(grassmann_distance(basis, u)) == pytest.approx(
                expected, rel=1e-3, abs=1e-6
            )

    def test_the_two_choices_agree_on_full_rank_bases(self) -> None:
        rng = np.random.default_rng(1)
        u, v = (jnp.asarray(rng.normal(size=(6, 3)), dtype=jnp.float32) for _ in range(2))
        default = float(grassmann_distance(u, v))
        assert float(grassmann_distance(u, v, rank_deficient="ye_lim")) == default

    @pytest.mark.parametrize(
        "deficient",
        [np.zeros((4, 2)), np.array([[1.0, 2.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])],
        ids=["zero", "repeated column"],
    )
    def test_a_rank_deficient_basis_is_nan_by_default(self, deficient: np.ndarray) -> None:
        """A basis spanning fewer than p dimensions is not a point of Gr(p, n)."""
        u = jnp.eye(4, 2)
        assert np.isnan(float(grassmann_distance(u, jnp.asarray(deficient, dtype=jnp.float32))))

    def test_ye_lim_counts_each_missing_angle_as_a_right_angle(self) -> None:
        """Ye & Lim 2016, Table 3: sqrt(abs(k - l) pi^2 / 4 + sum of the min(k, l) angles squared).

        The zero matrix spans {0} (k = 0) against a plane (l = 2): sqrt(2) pi / 2. A repeated column
        spans the line e1 (k = 1) inside the plane span(e1, e2) (l = 2): its one angle is 0, so pi / 2.
        """
        u = jnp.eye(4, 2)
        zero = jnp.zeros((4, 2))
        line = jnp.array([[1.0, 2.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        eps = float(jnp.finfo(jnp.float32).eps)
        zero_distance = float(grassmann_distance(u, zero, rank_deficient="ye_lim"))
        assert zero_distance == pytest.approx(np.sqrt(2.0) * np.pi / 2, rel=10 * eps)
        assert float(grassmann_distance(u, line, rank_deficient="ye_lim")) == pytest.approx(
            np.pi / 2, rel=10 * eps
        )
        assert float(grassmann_distance(zero, zero, rank_deficient="ye_lim")) == 0.0

    def test_different_dimensions_are_refused_by_default_and_measured_by_ye_lim(self) -> None:
        line, plane = jnp.eye(4, 1), jnp.eye(4, 2)
        with pytest.raises(ValueError, match="columns"):
            grassmann_distance(line, plane)
        assert float(grassmann_distance(line, plane, rank_deficient="ye_lim")) == pytest.approx(
            np.pi / 2, rel=10 * float(jnp.finfo(jnp.float32).eps)
        )

    def test_gradients_are_finite_for_a_scaled_basis(self) -> None:
        """QR keeps the gradient finite where an SVD's, with repeated singular values, is NaN."""
        rng = np.random.default_rng(2)
        u = jnp.asarray(np.linalg.qr(rng.normal(size=(5, 2)))[0], jnp.float32)
        w = jnp.asarray(np.linalg.qr(rng.normal(size=(5, 2)))[0], jnp.float32)
        gradient = jax.jit(jax.grad(grassmann_distance))(3.0 * u, w)
        assert bool(jnp.all(jnp.isfinite(gradient)))

    def test_refuses_an_unknown_choice(self) -> None:
        u = jnp.eye(4, 2)
        with pytest.raises(ValueError, match="rank_deficient"):
            grassmann_distance(u, u, rank_deficient="clamp")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("choice", "expected"),
        [
            ("nan", [np.sqrt(2.0) * np.pi / 2, 0.0, np.nan, np.nan]),
            ("ye_lim", [np.sqrt(2.0) * np.pi / 2, 0.0, np.pi / 2, np.sqrt(2.0) * np.pi / 2]),
        ],
    )
    def test_a_jitted_vmap_over_mixed_bases_gives_each_ones_distance(
        self, choice: RankDeficient, expected: list[float]
    ) -> None:
        """One batch: the orthogonal plane, a scaled basis of ``u``, a line, the zero matrix.

        The rank test and both branches are traced per lane, so each lane takes its own branch.
        """
        u = jnp.eye(4)[:, :2]
        line = jnp.stack([u[:, 0], 2.0 * u[:, 0]], axis=1)
        batch = jnp.stack([jnp.eye(4)[:, 2:], 2.0 * u, line, jnp.zeros((4, 2))])
        distance = functools.partial(grassmann_distance, rank_deficient=choice)
        out = np.asarray(jax.jit(jax.vmap(distance, in_axes=(None, 0)))(u, batch))
        eps = float(jnp.finfo(jnp.float32).eps)
        np.testing.assert_allclose(out, expected, rtol=10 * eps, atol=10 * eps)

    @pytest.mark.parametrize("choice", RANK_DEFICIENT_CHOICES)
    def test_the_gradient_at_a_rank_deficient_basis_is_zero_not_nan(
        self, choice: RankDeficient
    ) -> None:
        """QR reads a full-rank stand-in there (inner where), as its own gradient divides by zero.

        The rank-deficient value carries no gradient (the column space is not differentiable in
        the matrix where the rank drops), so it leaves a batch's other gradients finite.
        """
        u = jnp.eye(4)[:, :2]
        line = jnp.stack([u[:, 0], 2.0 * u[:, 0]], axis=1)
        distance = functools.partial(grassmann_distance, rank_deficient=choice)
        for deficient in (line, jnp.zeros((4, 2))):
            gradient = np.asarray(jax.jit(jax.grad(distance, argnums=1))(u, deficient))
            assert np.all(gradient == 0.0)

    @pytest.mark.parametrize(("factor", "full_rank"), [(10.0, True), (0.1, False)])
    def test_the_rank_follows_scipy_orths_tolerance_on_either_side_of_it(
        self, factor: float, full_rank: bool
    ) -> None:
        """A second column of size ``factor`` times ``scipy.linalg.orth``'s rank tolerance.

        The tolerance is ``max(singular values) * max(n, p) * eps``. A decade on either side of it
        exceeds the float32 error of the small singular value (``eps`` times the largest), so the
        rank is the side of the tolerance the column was built on: full (a distance) or not (NaN).
        """
        n, p = 6, 2
        q = np.linalg.qr(np.random.default_rng(3).normal(size=(n, p)))[0]
        tolerance = max(n, p) * float(jnp.finfo(jnp.float32).eps)
        basis = jnp.asarray(q * np.array([1.0, factor * tolerance]), dtype=jnp.float32)
        other = jnp.asarray(np.linalg.qr(np.random.default_rng(4).normal(size=(n, p)))[0])
        assert bool(np.isfinite(float(grassmann_distance(basis, other)))) is full_rank

    def test_the_rank_check_decomposes_no_n_by_p_basis(self) -> None:
        """The rank comes from the singular values of the QR factor ``R`` (``p x p``).

        ``u = QR`` with ``Q``'s columns orthonormal, so ``u`` and ``R`` share their singular
        values; the ``n x p`` SVDs the rank once took are ``p x p`` ones. The one ``n x p`` SVD left
        is the sines' (Knyazev and Argentati), of the component of one basis outside the other.
        """
        n, p = 64, 4
        u = jnp.ones((n, p), dtype=jnp.float32)
        jaxpr = jax.make_jaxpr(grassmann_distance)(u, u)

        def svd_operands(jaxpr: Jaxpr) -> list[tuple[int, ...]]:
            shapes = []
            for eqn in jaxpr.eqns:
                if eqn.primitive.name == "svd":
                    operand = eqn.invars[0].aval
                    assert isinstance(operand, ShapedArray)
                    shapes.append(tuple(operand.shape))
                for sub in jaxprs_in_params(eqn.params):
                    shapes.extend(svd_operands(sub))
            return shapes

        tall = [shape for shape in svd_operands(jaxpr.jaxpr) if shape[0] > p]
        assert tall == [(n, p)]

    def test_transforms_and_float64_accuracy(self) -> None:
        """Values and gradients match float64 under jit, vmap, scan, checkpoint, and grad(jit)."""
        rng = np.random.default_rng(169)
        u_np = np.linalg.qr(rng.standard_normal((32, 6)))[0].astype(np.float32)
        step = np.linalg.qr(rng.standard_normal((32, 6)))[0]
        v_np = np.linalg.qr(u_np.astype(np.float64) + 0.15 * step)[0].astype(np.float32)

        with jax.enable_x64(True):
            u64 = jnp.asarray(u_np, dtype=jnp.float64)
            v64 = jnp.asarray(v_np, dtype=jnp.float64)
            ref_val = np.asarray(np.linalg.norm(subspace_angles(u64, v64)), dtype=np.float64)

            def _grassmann_f64(a: jax.Array, b: jax.Array) -> jax.Array:
                qa, _ = jnp.linalg.qr(a)
                qb, _ = jnp.linalg.qr(b)
                overlap = qa.T @ qb
                cosines = jnp.clip(jnp.linalg.svd(overlap, compute_uv=False), 0.0, 1.0)
                outside = qb - qa @ overlap
                sines = jnp.clip(jnp.sort(jnp.linalg.svd(outside, compute_uv=False)), 0.0, 1.0)
                small = sines < (0.5**0.5)
                angles = jnp.where(
                    small,
                    jnp.arcsin(jnp.where(small, sines, 0.0)),
                    jnp.arccos(jnp.where(small, 0.0, cosines)),
                )
                return jnp.sqrt(jnp.sum(angles**2))

            cond_val = float(mixed_condition_number(_grassmann_f64, u64, v64))
            ref_grad = np.asarray(jax.grad(_grassmann_f64, argnums=0)(u64, v64), dtype=np.float64)
            cond_grad = float(mixed_condition_number(jax.grad(_grassmann_f64, argnums=0), u64, v64))

        u32 = jnp.asarray(u_np, dtype=jnp.float32)
        v32 = jnp.asarray(v_np, dtype=jnp.float32)

        assert_forward_error(
            jax.jit(grassmann_distance)(u32, v32),
            ref_val,
            condition=cond_val,
            what="jit(grassmann_distance)",
        )
        vmap_vals = jax.jit(jax.vmap(grassmann_distance))(
            jnp.stack([u32, v32]), jnp.stack([v32, u32])
        )
        assert_forward_error(
            vmap_vals[0], ref_val, condition=cond_val, what="vmap(grassmann_distance)[0]"
        )
        assert_forward_error(
            vmap_vals[1], ref_val, condition=cond_val, what="vmap(grassmann_distance)[1]"
        )
        _, scan_vals = jax.jit(
            lambda xs: jax.lax.scan(
                lambda carry, pair: (carry, grassmann_distance(pair[0], pair[1])),
                jnp.zeros((), dtype=jnp.float32),
                xs,
            )
        )((jnp.stack([u32, v32]), jnp.stack([v32, u32])))
        assert_forward_error(
            scan_vals[0], ref_val, condition=cond_val, what="scan(grassmann_distance)"
        )

        for label, grad_fn in (
            ("grad", jax.grad(grassmann_distance, argnums=0)),
            ("grad(jit)", jax.grad(jax.jit(grassmann_distance), argnums=0)),
            ("grad(checkpoint)", jax.grad(jax.checkpoint(grassmann_distance), argnums=0)),
        ):
            assert_forward_error(
                grad_fn(u32, v32),
                ref_grad,
                condition=cond_grad,
                what=f"{label}(grassmann_distance)",
            )

    def test_cuda_export_omits_gesvdj(self) -> None:
        """CUDA StableHLO export of value and gradient avoids cuSOLVER ``gesvdj``."""
        spec = jax.ShapeDtypeStruct((16, 4), jnp.float32)
        val_mlir = "\n".join(
            line
            for line in jax.export.export(jax.jit(grassmann_distance), platforms=("cuda",))(
                spec, spec
            )
            .mlir_module()
            .splitlines()
            if not line.lstrip().startswith("#loc")
        )
        grad_mlir = "\n".join(
            line
            for line in jax.export.export(
                jax.jit(jax.grad(grassmann_distance, argnums=0)), platforms=("cuda",)
            )(spec, spec)
            .mlir_module()
            .splitlines()
            if not line.lstrip().startswith("#loc")
        )
        assert "gesvdj" not in val_mlir
        assert "gesvdj" not in grad_mlir

    def test_float64_close_subspaces_match_scipy_subspace_angles(self) -> None:
        """Two 8D subspaces in R^64 separated by ~1e-9 keep float64 precision against SciPy."""
        rng = np.random.default_rng(177)
        u_np = np.linalg.qr(rng.normal(size=(64, 8)))[0]
        v_np = np.linalg.qr(u_np + 1e-9 * rng.normal(size=(64, 8)))[0]
        expected = np.float64(np.linalg.norm(subspace_angles(u_np, v_np)))

        with jax.enable_x64(True):
            u64 = jnp.asarray(u_np, dtype=jnp.float64)
            v64 = jnp.asarray(v_np, dtype=jnp.float64)
            got = grassmann_distance(u64, v64)
            assert got.dtype == jnp.float64
            cond = mixed_condition_number(grassmann_distance, u64, v64)
            assert_forward_error(
                got,
                expected,
                condition=cond,
                what="grassmann_distance float64 8-in-64 1e-9",
            )
            # float32, narrow floats, and integers stay float32 under x64.
            assert grassmann_distance(u64.astype(jnp.float32), v64.astype(jnp.float32)).dtype == (
                jnp.float32
            )
            assert grassmann_distance(u64.astype(jnp.float16), v64.astype(jnp.float16)).dtype == (
                jnp.float32
            )
            assert grassmann_distance(
                jnp.eye(4, 2, dtype=jnp.int32), jnp.eye(4, 2, dtype=jnp.int32)
            ).dtype == (jnp.float32)
            assert grassmann_distance(
                jnp.eye(4, 2, dtype=jnp.int64), jnp.eye(4, 2, dtype=jnp.int64)
            ).dtype == (jnp.float32)


class TestStiefelDistance:
    """Tests for stiefel_distance."""

    def test_identical_frames(self) -> None:
        """Distance between identical frames is 0."""
        u = jnp.eye(3, 2)
        result = stiefel_distance(u, u)
        assert result == pytest.approx(0.0, abs=1e-4)

    def test_known_value(self) -> None:
        """Known Frobenius distance between simple orthonormal frames."""
        u = jnp.eye(3, 2)
        v = jnp.array(
            [
                [0.0, 1.0],
                [1.0, 0.0],
                [0.0, 0.0],
            ]
        )
        # ||U - V||_F for swapped first two columns
        expected = float(jnp.linalg.norm(u - v))
        result = stiefel_distance(u, v)
        assert result == pytest.approx(expected, abs=1e-4)

    def test_symmetric(self) -> None:
        """d(U, V) = d(V, U)."""
        u = jnp.eye(3, 2)
        v = jnp.array(
            [
                [0.0, 1.0],
                [1.0, 0.0],
                [0.0, 0.0],
            ]
        )
        assert stiefel_distance(u, v) == pytest.approx(stiefel_distance(v, u), abs=1e-4)

    def test_basis_dependent(self) -> None:
        """Same subspace, different basis gives nonzero (unlike Grassmann)."""
        u = jnp.eye(3, 2)  # span{e1, e2}
        c, s = jnp.cos(0.3), jnp.sin(0.3)
        rot = jnp.array([[c, -s], [s, c], [0.0, 0.0]])
        # Same subspace but different orthonormal basis
        result = stiefel_distance(u, rot)
        assert result > 0.01  # Should be nonzero

    def test_full_frame_frobenius(self) -> None:
        """p=n: Frobenius distance between orthogonal matrices."""
        u = jnp.eye(3)
        # Rotation around z-axis by 30 degrees
        angle = jnp.pi / 6
        c, s = jnp.cos(angle), jnp.sin(angle)
        v = jnp.array(
            [
                [c, -s, 0.0],
                [s, c, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        result = stiefel_distance(u, v)
        expected = float(jnp.linalg.norm(u - v))
        assert result == pytest.approx(expected, abs=1e-4)

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array."""
        u = jnp.eye(3, 2)
        result = stiefel_distance(u, u)
        assert isinstance(result, jax.Array)


class TestUltrahyperbolicDistance:
    """Tests for ultrahyperbolic_distance."""

    def test_lorentz_special_case(self) -> None:
        """signature=(1, n) is lorentz_distance, the same haversine computation."""
        # Points on the hyperboloid: -x0^2 + x1^2 + x2^2 = -1
        a = jnp.array([jnp.sqrt(2.0), 1.0, 0.0])
        b = jnp.array([jnp.sqrt(5.0), 2.0, 0.0])
        assert float(ultrahyperbolic_distance(a, b, signature=(1, 2))) == float(
            lorentz_distance(a, b)
        )

    @pytest.mark.parametrize(
        ("point", "signature"),
        [
            ([2.0**0.5, 1.0, 0.0], (1, 2)),
            ([1.0, 0.0, 0.0, 0.0], (2, 2)),
            ([2.0**0.5, 2.0**0.5, 1.0, 1.0, 0.5], (3, 2)),
        ],
    )
    def test_identical_points_are_exactly_zero_with_a_zero_gradient(
        self, point: list[float], signature: tuple[int, int]
    ) -> None:
        """One point given as both arguments: distance 0 and gradient 0, with no floor."""
        a = jnp.asarray(point, dtype=jnp.float32)
        assert float(ultrahyperbolic_distance(a, a, signature=signature)) == 0.0
        gradient = jax.grad(lambda x: ultrahyperbolic_distance(x, x, signature=signature))(a)
        assert np.all(np.asarray(gradient) == 0.0)

    @pytest.mark.parametrize("angle", [0.3, 1.0, 2.5])
    def test_a_timelike_pair_is_at_the_angle_between_them(self, angle: float) -> None:
        """On (2, 2), (1, 0, 0, 0) and (cos t, sin t, 0, 0) have u = cos t, so d = t (Bengtsson eq. 20).

        The tolerance is a few float32 roundings of the half-angle ``atan2`` form, 10 eps relative.
        """
        a = jnp.array([1.0, 0.0, 0.0, 0.0])
        b = jnp.array([np.cos(angle), np.sin(angle), 0.0, 0.0], dtype=jnp.float32)
        result = float(ultrahyperbolic_distance(a, b, signature=(2, 2)))
        assert result == pytest.approx(angle, rel=10 * float(jnp.finfo(jnp.float32).eps))

    @pytest.mark.parametrize("rapidity", [0.5, 1.5])
    def test_a_spacelike_pair_is_at_the_hyperbolic_angle_between_them(
        self, rapidity: float
    ) -> None:
        """On (2, 2), (1, 0, 0, 0) and (cosh s, 0, sinh s, 0) have u = cosh s, so d = s (eq. 19)."""
        a = jnp.array([1.0, 0.0, 0.0, 0.0])
        b = jnp.array([np.cosh(rapidity), 0.0, np.sinh(rapidity), 0.0], dtype=jnp.float32)
        result = float(ultrahyperbolic_distance(a, b, signature=(2, 2)))
        assert result == pytest.approx(rapidity, rel=10 * float(jnp.finfo(jnp.float32).eps))

    @pytest.mark.parametrize("rapidity", [0.5, 1.5])
    def test_a_disconnected_pair_is_at_the_broken_geodesic_length(self, rapidity: float) -> None:
        """(1, 0, 0, 0) and (-cosh s, 0, sinh s, 0) have u = -cosh s < -1: no geodesic joins them.

        The default is the broken geodesic through -x (Law & Stam 2020, p. 5; QGCN): its first leg,
        x to -x, has length pi, and -x and y are spacelike at distance s. With
        ``disconnected="nan"`` the undefined distance is NaN.
        """
        a = jnp.array([1.0, 0.0, 0.0, 0.0])
        b = jnp.array([-np.cosh(rapidity), 0.0, np.sinh(rapidity), 0.0], dtype=jnp.float32)
        broken = float(ultrahyperbolic_distance(a, b, signature=(2, 2)))
        assert broken == pytest.approx(np.pi + rapidity, rel=10 * float(jnp.finfo(jnp.float32).eps))
        assert np.isnan(float(ultrahyperbolic_distance(a, b, signature=(2, 2), disconnected="nan")))

    @pytest.mark.parametrize("rapidity", [0.5, 1.5])
    def test_the_two_sheets_of_the_hyperboloid(self, rapidity: float) -> None:
        """At (1, 2), points on opposite sheets have no geodesic; a pair on the lower sheet does.

        (1, 0, 0) and (-cosh s, sinh s, 0) sit on opposite sheets: the broken geodesic is pi + s,
        as -a and b share the lower sheet at distance s. Two lower-sheet points are the mirror
        image of an upper-sheet pair, at that pair's distance.
        """
        eps = float(jnp.finfo(jnp.float32).eps)
        a = jnp.array([1.0, 0.0, 0.0])
        lower = jnp.array([-np.cosh(rapidity), np.sinh(rapidity), 0.0], dtype=jnp.float32)
        broken = float(ultrahyperbolic_distance(a, lower, signature=(1, 2)))
        assert broken == pytest.approx(np.pi + rapidity, rel=10 * eps)
        assert np.isnan(
            float(ultrahyperbolic_distance(a, lower, signature=(1, 2), disconnected="nan"))
        )
        mirrored = float(ultrahyperbolic_distance(-a, lower, signature=(1, 2)))
        assert mirrored == pytest.approx(rapidity, rel=10 * eps)

    def test_the_broken_geodesic_meets_the_timelike_branch_at_pi(self) -> None:
        """At u = -1 both branches reach pi, so the default is continuous across the boundary."""
        a = jnp.array([1.0, 0.0, 0.0, 0.0])
        near = np.pi - 1e-3
        just_connected = jnp.array([np.cos(near), np.sin(near), 0.0, 0.0], dtype=jnp.float32)
        just_disconnected = jnp.array([-np.cosh(1e-3), 0.0, np.sinh(1e-3), 0.0], dtype=jnp.float32)
        before = float(ultrahyperbolic_distance(a, just_connected, signature=(2, 2)))
        after = float(ultrahyperbolic_distance(a, just_disconnected, signature=(2, 2)))
        assert before == pytest.approx(np.pi - 1e-3, abs=1e-5)
        assert after == pytest.approx(np.pi + 1e-3, abs=1e-5)

    @pytest.mark.parametrize(
        "pair",
        [
            ([1.0, 0.0, 0.0, 0.0], [0.6, 0.8, 0.0, 0.0]),
            ([1.0, 0.0, 0.0, 0.0], [1.25, 0.0, 0.75, 0.0]),
            ([1.0, 0.0, 0.0, 0.0], [-1.25, 0.0, 0.75, 0.0]),
        ],
        ids=["timelike", "spacelike", "disconnected"],
    )
    def test_gradients_are_finite_in_every_regime(
        self, pair: tuple[list[float], list[float]]
    ) -> None:
        a, b = (jnp.asarray(p, dtype=jnp.float32) for p in pair)
        gradient = jax.grad(lambda x: ultrahyperbolic_distance(x, b, signature=(2, 2)))(a)
        assert np.all(np.isfinite(np.asarray(gradient)))

    def test_jit_with_the_static_choice(self) -> None:
        a = jnp.array([1.0, 0.0, 0.0, 0.0])
        b = jnp.array([-1.25, 0.0, 0.75, 0.0])
        jitted = jax.jit(ultrahyperbolic_distance, static_argnames=("signature", "disconnected"))
        eager = float(ultrahyperbolic_distance(a, b, signature=(2, 2)))
        assert float(jitted(a, b, signature=(2, 2))) == eager
        assert np.isnan(float(jitted(a, b, signature=(2, 2), disconnected="nan")))

    @pytest.mark.parametrize(
        ("signature", "disconnected", "message"),
        [
            ((0, 4), "broken_geodesic", "timelike"),
            ((1, 2), "broken_geodesic", "4 coordinates"),
            ((2, 2), "clamp", "disconnected"),
        ],
    )
    def test_refuses_a_signature_or_choice_it_cannot_honour(
        self, signature: tuple[int, int], disconnected: str, message: str
    ) -> None:
        """(0, q) has no points (<x, x> = -1 needs a timelike coordinate); p + q is the size."""
        a = jnp.array([1.0, 0.0, 0.0, 0.0])
        with pytest.raises(ValueError, match=message):
            ultrahyperbolic_distance(a, a, signature=signature, disconnected=disconnected)  # type: ignore[arg-type]

    def test_symmetric(self) -> None:
        """d(a, b) = d(b, a)."""
        a = jnp.array([jnp.sqrt(2.0), 1.0, 0.0])
        b = jnp.array([jnp.sqrt(5.0), 2.0, 0.0])
        assert ultrahyperbolic_distance(a, b, signature=(1, 2)) == pytest.approx(
            ultrahyperbolic_distance(b, a, signature=(1, 2)), abs=1e-4
        )

    def test_different_signatures(self) -> None:
        """Different (p, q) gives different distances."""
        # Create valid points for (1,3) and (2,2) signatures
        a_13 = jnp.array([jnp.sqrt(3.0), 1.0, 1.0, 0.0])
        b_13 = jnp.array([jnp.sqrt(6.0), 2.0, 1.0, 0.0])

        a_22 = jnp.array([jnp.sqrt(2.0), jnp.sqrt(2.0), 1.0, 1.0])
        b_22 = jnp.array([jnp.sqrt(3.0), jnp.sqrt(3.0), 2.0, 1.0])

        d1 = ultrahyperbolic_distance(a_13, b_13, signature=(1, 3))
        d2 = ultrahyperbolic_distance(a_22, b_22, signature=(2, 2))
        # Different signatures, different geometry — distances should differ
        assert d1 != pytest.approx(d2, abs=0.01)

    def test_returns_jax_scalar(self) -> None:
        """Result should be a JAX scalar array."""
        a = jnp.array([jnp.sqrt(2.0), 1.0, 0.0])
        result = ultrahyperbolic_distance(a, a, signature=(1, 2))
        assert isinstance(result, jax.Array)


class TestSPDDegenerateEigenvalueAD:
    """Verify degenerate-eigenvalue, floored-spectrum, and transform AD on SPD metrics."""

    def test_spd_metrics_hessian_hvp_and_degenerate_gradients(self) -> None:
        """``spd_affine_invariant_distance`` and ``spd_log_euclidean_distance`` match exact HVPs."""
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            a0 = 4.0 * jnp.eye(3, dtype=jnp.float64)
            v = jnp.array([[1.0, 0.3, -0.2], [0.3, -0.5, 0.4], [-0.2, 0.4, 0.7]], dtype=jnp.float64)
            b_deg = 2.0 * jnp.eye(3, dtype=jnp.float64)

            # Closed-form analytic Hessian of g(t) = ||log(4I + tV) - log(2)I||_F:
            #   H(4I)[V] = ((1 - log 2) / (16 sqrt(3) log 2)) V - (tr(V) / (48 sqrt(3) log 2)) I
            def hvp_aff(a: jax.Array) -> jax.Array:
                h = jax.hessian(lambda x: spd_affine_invariant_distance(x, b_deg))(a)
                return jnp.tensordot(h, v, axes=([2, 3], [0, 1]))

            def hvp_log(a: jax.Array) -> jax.Array:
                h = jax.hessian(lambda x: spd_log_euclidean_distance(x, b_deg))(a)
                return jnp.tensordot(h, v, axes=([2, 3], [0, 1]))

            hvp_aff_ad = hvp_aff(a0)
            hvp_log_ad = hvp_log(a0)
            log2 = float(np.log(2.0))
            s3 = float(np.sqrt(3.0))
            hvp_exact = ((1.0 - log2) / (16.0 * s3 * log2)) * v - (
                jnp.trace(v) / (48.0 * s3 * log2)
            ) * jnp.eye(3, dtype=jnp.float64)
            assert_forward_error(
                hvp_aff_ad,
                hvp_exact,
                condition=mixed_condition_number(hvp_aff, a0),
                what="spd_affine_invariant Hessian HVP",
            )
            assert_forward_error(
                hvp_log_ad,
                hvp_exact,
                condition=mixed_condition_number(hvp_log, a0),
                what="spd_log_euclidean Hessian HVP",
            )

            eye3 = jnp.eye(3, dtype=jnp.float64)
            g_eye = jax.grad(lambda a: spd_affine_invariant_distance(a, eye3))(eye3)
            assert float(jnp.max(jnp.abs(g_eye))) == 0.0
            g_same = jax.grad(lambda a: spd_affine_invariant_distance(a, b_deg))(b_deg)
            assert jnp.all(jnp.isfinite(g_same))

            check_grads(
                lambda a: spd_affine_invariant_distance(a, b_deg),
                (a0,),
                order=2,
                modes=("fwd", "rev"),
                eps=1e-6,
            )
            check_grads(
                lambda a: spd_log_euclidean_distance(a, b_deg),
                (a0,),
                order=2,
                modes=("fwd", "rev"),
                eps=1e-6,
            )

    def test_spd_metrics_rank_deficient_and_wide_spectrum_gradients(self) -> None:
        """Rank-deficient and wide-spectrum covariance inputs yield finite, exact metric grads."""
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            a_diag = jnp.diag(jnp.array([3.0, 2.0, 0.0], dtype=jnp.float64))
            zero_mu = jnp.zeros((3,), dtype=jnp.float64)
            eye3 = jnp.eye(3, dtype=jnp.float64)

            def fid_grad_entry(ca: jax.Array) -> jax.Array:
                return jax.grad(lambda m: frechet_distance(zero_mu, m, zero_mu, eye3))(ca)[2, 2]

            assert_forward_error(
                fid_grad_entry(a_diag),
                jnp.float64(1.0),
                condition=mixed_condition_number(fid_grad_entry, a_diag),
                what="FID floored",
            )

            a_le = jnp.diag(jnp.array([2.0, 1.0, 0.0], dtype=jnp.float64))
            g_le = jax.grad(lambda a: spd_log_euclidean_distance(a, eye3))(a_le)
            assert float(jnp.abs(g_le[2, 2])) == 0.0

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
            theta = jnp.float32(0.4)
            rot32 = jnp.array(
                [[jnp.cos(theta), -jnp.sin(theta)], [jnp.sin(theta), jnp.cos(theta)]],
                dtype=jnp.float32,
            )
            eye2_32 = jnp.eye(2, dtype=jnp.float32)
            for lam in ([1.0, 1e-8], [100.0, 1e-6]):
                mat = rot32 @ jnp.diag(jnp.array(lam, dtype=jnp.float32)) @ rot32.T
                g_aff = jax.grad(lambda m: spd_affine_invariant_distance(m, eye2_32))(mat)
                g_le = jax.grad(lambda m: spd_log_euclidean_distance(m, eye2_32))(mat)
                assert jnp.all(jnp.isfinite(g_aff))
                assert jnp.all(jnp.isfinite(g_le))

    def test_spd_metrics_jit_vmap_grad_and_single_syevd_per_operator(self) -> None:
        """SPD metrics compose under jit/vmap/grad and compile one syevd per matrix_log_spd."""
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            a = jnp.array([[3.0, 0.5, -0.2], [0.5, 2.0, 0.3], [-0.2, 0.3, 1.5]], dtype=jnp.float64)
            b = jnp.array(
                [[2.2, -0.1, 0.2], [-0.1, 1.8, -0.3], [0.2, -0.3, 2.5]], dtype=jnp.float64
            )

            compiled = (
                jax.jit(jax.grad(lambda m: spd_log_euclidean_distance(m, b))).lower(a).compile()
            )
            hlo = compiled.as_text() or ""
            # One syevd for log(a) (and its custom_jvp) + at most one for constant log(b).
            assert len(re.findall(r"custom-call.*syevd", hlo)) <= 2

            batch_a = jnp.stack([a, 1.5 * a, 2.0 * a], axis=0)
            batch_b = jnp.stack([b, 0.8 * b, 1.2 * b], axis=0)
            for fn in (spd_affine_invariant_distance, spd_log_euclidean_distance):
                vmapped_val = jax.jit(jax.vmap(fn))(batch_a, batch_b)
                loop_val = jnp.stack([fn(batch_a[i], batch_b[i]) for i in range(3)])
                val_cond = max(mixed_condition_number(fn, batch_a[i], batch_b[i]) for i in range(3))
                assert_forward_error(
                    vmapped_val, loop_val, condition=val_cond, what=f"vmap {fn.__name__}"
                )

                grad_fn = jax.grad(fn)
                vmapped_grad = jax.jit(jax.vmap(grad_fn))(batch_a, batch_b)
                loop_grad = jnp.stack([grad_fn(batch_a[i], batch_b[i]) for i in range(3)])
                grad_cond = max(
                    mixed_condition_number(grad_fn, batch_a[i], batch_b[i]) for i in range(3)
                )
                assert_forward_error(
                    vmapped_grad, loop_grad, condition=grad_cond, what=f"vmap grad {fn.__name__}"
                )
