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
from substrax.testing.accuracy import assert_forward_error

from calibrax.metrics._spd import matrix_inv_sqrtm, matrix_log_spd, matrix_sqrtm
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
    """Verify degenerate-eigenvalue AD, floored tangents, and kernel regions for SPD operators."""

    def test_spd_spectral_operators_exact_through_third_order_at_degenerate_identity(self) -> None:
        """``matrix_sqrtm``, ``matrix_inv_sqrtm``, and ``matrix_log_spd`` match exact Taylor jets
        at well-conditioned spectra (kappa <= 4).
        """
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            a0 = 4.0 * jnp.eye(3, dtype=jnp.float64)
            v = jnp.array([[1.0, 0.3, -0.2], [0.3, -0.5, 0.4], [-0.2, 0.4, 0.7]], dtype=jnp.float64)
            v2 = v @ v
            v3 = v2 @ v
            t0 = jnp.float64(0.0)

            # At a0 = 4I, kappa(a0) = 1.0; k-th derivative of f(4I + tV) has condition factor
            # <= 2^k from k nested Lyapunov / expm solves (1st: 2, 2nd: 4, 3rd: 8).
            # sqrt(4I + tV) = 2I + (1/4) t V - (1/64) t^2 V^2 + (1/512) t^3 V^3
            f_sqrt = lambda t: matrix_sqrtm(a0 + t * v)  # noqa: E731
            assert_forward_error(jax.jacfwd(f_sqrt)(t0), 0.25 * v, condition=2.0, what="sqrt d1")
            assert_forward_error(
                jax.jacfwd(jax.jacfwd(f_sqrt))(t0),
                -(1.0 / 32.0) * v2,
                condition=4.0,
                what="sqrt d2",
            )
            assert_forward_error(
                jax.jacfwd(jax.jacfwd(jax.jacfwd(f_sqrt)))(t0),
                (3.0 / 256.0) * v3,
                condition=8.0,
                what="sqrt d3",
            )

            # (4I + tV)^{-1/2} = (1/2)I - (1/16) t V + (3/256) t^2 V^2 - (5/2048) t^3 V^3
            f_inv = lambda t: matrix_inv_sqrtm(a0 + t * v)  # noqa: E731
            assert_forward_error(
                jax.jacfwd(f_inv)(t0), -(1.0 / 16.0) * v, condition=2.0, what="inv_sqrt d1"
            )
            assert_forward_error(
                jax.jacfwd(jax.jacfwd(f_inv))(t0),
                (3.0 / 128.0) * v2,
                condition=4.0,
                what="inv_sqrt d2",
            )
            assert_forward_error(
                jax.jacfwd(jax.jacfwd(jax.jacfwd(f_inv)))(t0),
                -(15.0 / 1024.0) * v3,
                condition=8.0,
                what="inv_sqrt d3",
            )

            # log(4I + tV) = log(4)I + (1/4) t V - (1/32) t^2 V^2 + (1/192) t^3 V^3
            f_log = lambda t: matrix_log_spd(a0 + t * v)  # noqa: E731
            assert_forward_error(jax.jacfwd(f_log)(t0), 0.25 * v, condition=2.0, what="log d1")
            assert_forward_error(
                jax.jacfwd(jax.jacfwd(f_log))(t0), -(1.0 / 16.0) * v2, condition=4.0, what="log d2"
            )
            assert_forward_error(
                jax.jacfwd(jax.jacfwd(jax.jacfwd(f_log)))(t0),
                (1.0 / 32.0) * v3,
                condition=8.0,
                what="log d3",
            )

            # Reverse-mode gradients and Hessians at degenerate SPD matrices (a0 = 4I, b_deg = 2I)
            # match the closed-form analytic Hessian of ||log(A) - log(2) I||_F:
            #   g(t) = ||log(4I + tV) - log(2)I||_F
            #   H(4I)[V] = ((1 - log 2) / (16 sqrt(3) log 2)) V - (tr(V) / (48 sqrt(3) log 2)) I
            b_deg = 2.0 * jnp.eye(3, dtype=jnp.float64)
            aff_fn = lambda a: spd_affine_invariant_distance(a, b_deg)  # noqa: E731
            log_fn = lambda a: spd_log_euclidean_distance(a, b_deg)  # noqa: E731
            h_aff = jax.hessian(aff_fn)(a0)
            h_log = jax.hessian(log_fn)(a0)
            hvp_aff_ad = jnp.tensordot(h_aff, v, axes=([2, 3], [0, 1]))
            hvp_log_ad = jnp.tensordot(h_log, v, axes=([2, 3], [0, 1]))
            log2 = float(np.log(2.0))
            s3 = float(np.sqrt(3.0))
            hvp_exact = ((1.0 - log2) / (16.0 * s3 * log2)) * v - (
                jnp.trace(v) / (48.0 * s3 * log2)
            ) * jnp.eye(3, dtype=jnp.float64)
            assert_forward_error(
                hvp_aff_ad, hvp_exact, condition=8.0, what="spd_affine_invariant Hessian HVP"
            )
            assert_forward_error(
                hvp_log_ad, hvp_exact, condition=8.0, what="spd_log_euclidean Hessian HVP"
            )
            eye3 = jnp.eye(3, dtype=jnp.float64)
            g_eye = jax.grad(lambda a: spd_affine_invariant_distance(a, eye3))(eye3)
            assert float(jnp.max(jnp.abs(g_eye))) == 0.0
            g_same = jax.grad(lambda a: spd_affine_invariant_distance(a, b_deg))(b_deg)
            assert jnp.all(jnp.isfinite(g_same))

    def test_spd_floored_eigenvalue_gradients_match_finite_differences(self) -> None:
        """First- and second-order AD at floored eigenvalues match f(max(lambda, eps))."""
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            a_diag = jnp.diag(jnp.array([3.0, 2.0, 0.0], dtype=jnp.float64))
            q_orth, _ = jnp.linalg.qr(
                jnp.array([[1.0, 2.0, -1.0], [0.5, -1.0, 2.0], [1.5, 0.3, 0.7]], dtype=jnp.float64)
            )
            a_rot = q_orth @ a_diag @ q_orth.T
            eps = 1e-4

            for fn in (matrix_sqrtm, matrix_inv_sqrtm, matrix_log_spd):
                for mat in (a_diag, a_rot):
                    check_grads(
                        lambda m, f=fn: f(m, eps=eps),
                        (mat,),
                        order=1,
                        modes=("fwd", "rev"),
                        eps=1e-6,
                        atol=1e-5,
                        rtol=1e-5,
                    )

            # Second-order AD across 1-floored, 2-floored, repeated-active+floored,
            # active+repeated-floored, and all-floored spectra with eps=0.1 clear of the kink.
            floored_cases = (
                q_orth @ jnp.diag(jnp.array([3.0, 2.0, 0.01], dtype=jnp.float64)) @ q_orth.T,
                q_orth @ jnp.diag(jnp.array([3.0, 0.02, 0.01], dtype=jnp.float64)) @ q_orth.T,
                q_orth @ jnp.diag(jnp.array([2.0, 2.0, 0.01], dtype=jnp.float64)) @ q_orth.T,
                q_orth @ jnp.diag(jnp.array([3.0, 0.01, 0.01], dtype=jnp.float64)) @ q_orth.T,
                q_orth @ jnp.diag(jnp.array([0.02, 0.01, -0.05], dtype=jnp.float64)) @ q_orth.T,
            )
            eps_floor = 0.1
            for fn in (matrix_sqrtm, matrix_inv_sqrtm, matrix_log_spd):
                for mat in floored_cases:
                    check_grads(
                        lambda m, f=fn: f(m, eps=eps_floor),
                        (mat,),
                        order=2,
                        modes=("fwd", "rev"),
                        eps=1e-6,
                        atol=1e-5,
                        rtol=1e-5,
                    )

            # Exact kink (eigenvalues equal to eps) stays finite under debug_nans/debug_infs.
            a_kink = q_orth @ jnp.diag(jnp.array([3.0, 0.1, 0.1], dtype=jnp.float64)) @ q_orth.T
            for fn in (matrix_sqrtm, matrix_inv_sqrtm, matrix_log_spd):
                g_kink = jax.grad(lambda m, f=fn: jnp.sum(f(m, eps=eps_floor)))(a_kink)
                h_kink = jax.hessian(lambda m, f=fn: jnp.sum(f(m, eps=eps_floor)))(a_kink)
                assert jnp.all(jnp.isfinite(g_kink))
                assert jnp.all(jnp.isfinite(h_kink))

            # Exact downstream rank-deficient covariance gradients (FID and SPD log-Euclidean).
            zero_mu = jnp.zeros((3,), dtype=jnp.float64)
            eye3 = jnp.eye(3, dtype=jnp.float64)
            g_fid = jax.grad(lambda ca: frechet_distance(zero_mu, ca, zero_mu, eye3))(a_diag)
            assert_forward_error(g_fid[2, 2], jnp.float64(1.0), condition=2.0, what="FID floored")

            a_le = jnp.diag(jnp.array([2.0, 1.0, 0.0], dtype=jnp.float64))
            g_le = jax.grad(lambda a: spd_log_euclidean_distance(a, eye3))(a_le)
            assert float(jnp.abs(g_le[2, 2])) == 0.0

        # Float32 conditioning: floored mode at default eps=1e-8 must not amplify Q-subspace
        # rounding noise by f'(eps) (~1e8 for log, ~5e11 for inv_sqrt).
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
            q32, _ = jnp.linalg.qr(
                jnp.array([[1.0, 2.0, -1.0], [0.5, -1.0, 2.0], [1.5, 0.3, 0.7]], dtype=jnp.float32)
            )
            m32 = q32 @ jnp.diag(jnp.array([3.0, 2.0, -1e-4], dtype=jnp.float32)) @ q32.T
            f32_results = {
                fn.__name__: (
                    jax.grad(lambda m, f=fn: jnp.sum(f(m, eps=1e-8)))(m32),
                    jax.hessian(lambda m, f=fn: jnp.sum(f(m, eps=1e-8)))(m32),
                )
                for fn in (matrix_sqrtm, matrix_inv_sqrtm, matrix_log_spd)
            }
        with jax.enable_x64(True):
            m64 = jnp.asarray(np.asarray(m32), dtype=jnp.float64)
            for fn in (matrix_sqrtm, matrix_inv_sqrtm, matrix_log_spd):
                g32, h32 = f32_results[fn.__name__]
                g64 = jax.grad(lambda m, f=fn: jnp.sum(f(m, eps=1e-8)))(m64)
                h64 = jax.hessian(lambda m, f=fn: jnp.sum(f(m, eps=1e-8)))(m64)
                # Active spectrum [3, 2] has kappa = 1.5; Hessian scales by kappa^2 * ||f'||.
                assert_forward_error(
                    g32, g64, condition=4.0, what=f"f32 floored grad {fn.__name__}"
                )
                assert_forward_error(
                    h32, h64, condition=16.0, what=f"f32 floored hess {fn.__name__}"
                )

    def test_matrix_log_spd_three_region_kernel_sweep(self) -> None:
        """Sweep all three Daleckii-Krein log-kernel regions (series, arctanh, wide) on diag(a, b)."""
        # Ratios spanning small (|t|<1e-3, including t~8e-4 sensitive to t^2/3), exact boundaries
        # (1e-3, 0.5), mid arctanh (1e-3 <= |t| < 0.5), and wide (|t| >= 0.5).
        t_targets = [1e-5, 5e-4, 8e-4, 1e-3, 0.05, 0.25, 0.499, 0.5, 0.8, 0.999]
        for enable_x64, dtype in ((False, jnp.float32), (True, jnp.float64)):
            with (
                jax.enable_x64(enable_x64),
                jax.numpy_dtype_promotion("strict"),
                jax.debug_nans(True),
                jax.debug_infs(True),
            ):
                tangent = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=dtype)
                for t_val in t_targets:
                    a_val = 1.0 + t_val
                    b_val = 1.0 - t_val
                    # Exact float64 divided difference (log(a) - log(b)) / (a - b).
                    ref_phi = float((np.log(a_val) - np.log(b_val)) / (a_val - b_val))
                    mat = jnp.diag(jnp.array([a_val, b_val], dtype=dtype))
                    _, dlog = jax.jvp(matrix_log_spd, (mat,), (tangent,))
                    assert_forward_error(
                        dlog[0, 1],
                        np.float64(ref_phi),
                        condition=1.0,
                        what=f"log kernel {dtype} t={t_val}",
                    )

    def test_spd_single_eigh_compiled_and_batched_inputs(self) -> None:
        """Compiled jvp/grad/hessian run at most one eigh; batched (..., d, d) inputs are supported."""
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            a = jnp.array([[3.0, 0.5, -0.2], [0.5, 2.0, 0.3], [-0.2, 0.3, 1.5]], dtype=jnp.float64)
            v = jnp.array([[0.2, 0.3, -0.4], [0.3, -0.1, 0.5], [-0.4, 0.5, 0.6]], dtype=jnp.float64)
            for fn in (matrix_sqrtm, matrix_inv_sqrtm, matrix_log_spd):
                for compiled in (
                    jax.jit(lambda m, dm, f=fn: jax.jvp(f, (m,), (dm,))).lower(a, v).compile(),
                    jax.jit(jax.grad(lambda m, f=fn: jnp.sum(f(m)))).lower(a).compile(),
                    jax.jit(jax.hessian(lambda m, f=fn: jnp.sum(f(m)))).lower(a).compile(),
                ):
                    hlo = compiled.as_text() or ""
                    eigh_calls = len(re.findall(r"custom-call.*syevd", hlo))
                    assert eigh_calls <= 1, f"{fn.__name__} compiled {eigh_calls} syevd calls"

            # Batched (5, 4, 4) primal, jvp, and grad match vmap.
            eye4 = jnp.eye(4, dtype=jnp.float64)
            batch_a = jnp.stack([(i + 1.5) * eye4 + 0.1 * jnp.ones((4, 4)) for i in range(5)])
            batch_v = jnp.stack([0.2 * eye4 for _ in range(5)])
            for fn in (matrix_sqrtm, matrix_inv_sqrtm, matrix_log_spd):
                val_b, dval_b = jax.jvp(fn, (batch_a,), (batch_v,))
                val_v, dval_v = jax.vmap(lambda m, dm, f=fn: jax.jvp(f, (m,), (dm,)))(
                    batch_a, batch_v
                )
                assert val_b.shape == (5, 4, 4)
                assert_forward_error(val_b, val_v, condition=2.0, what=f"batched {fn.__name__}")
                assert_forward_error(
                    dval_b, dval_v, condition=2.0, what=f"batched jvp {fn.__name__}"
                )
                with pytest.raises(ValueError, match="square matrices"):
                    fn(jnp.ones((3, 4), dtype=jnp.float64))

    def test_matrix_log_spd_wide_spectrum_and_noncommuting_partial_degeneracy(self) -> None:
        """Three-region Daleckii-Krein kernel handles wide ratios and non-commuting degeneracies."""
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
            theta = jnp.float32(0.4)
            rot32 = jnp.array(
                [[jnp.cos(theta), -jnp.sin(theta)], [jnp.sin(theta), jnp.cos(theta)]],
                dtype=jnp.float32,
            )
            eye2_32 = jnp.eye(2, dtype=jnp.float32)
            for lam in ([1.0, 1e-8], [100.0, 1e-6]):
                mat = rot32 @ jnp.diag(jnp.array(lam, dtype=jnp.float32)) @ rot32.T
                g_log = jax.grad(lambda m: jnp.sum(matrix_log_spd(m)))(mat)
                g_aff = jax.grad(lambda m: spd_affine_invariant_distance(m, eye2_32))(mat)
                g_le = jax.grad(lambda m: spd_log_euclidean_distance(m, eye2_32))(mat)
                assert jnp.all(jnp.isfinite(g_log))
                assert jnp.all(jnp.isfinite(g_aff))
                assert jnp.all(jnp.isfinite(g_le))

        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            # Wide spectrum strictly above default eps=1e-8 where t = (l1-l2)/(l1+l2) rounds to 1.0
            # in float64 (kappa = 1e17), verifying the wide branch avoids arctanh(+-1) infinities.
            wide64 = jnp.diag(jnp.array([1e10, 1e-7], dtype=jnp.float64))
            g_wide64 = jax.grad(lambda m: jnp.sum(matrix_log_spd(m)))(wide64)
            assert jnp.all(jnp.isfinite(g_wide64))
            assert_forward_error(
                jnp.diag(g_wide64),
                jnp.array([1e-10, 1e7], dtype=jnp.float64),
                condition=1.0,
                what="wide64 diag(grad(sum(log)))",
            )

            # Non-commuting partially-degenerate 3x3 matrix (eigenvalues [4, 4, 1], kappa = 4):
            # verify 1st, 2nd, 3rd directional derivatives of X(t)^2 = A(t) and exp(L(t)) = A(t)
            # using problem-conditioned scales derived from kappa = 4 and ||V||_F.
            a_part = jnp.diag(jnp.array([4.0, 4.0, 1.0], dtype=jnp.float64))
            v = jnp.array(
                [[0.3, 0.2, -0.5], [0.2, -0.4, 0.6], [-0.5, 0.6, 0.1]],
                dtype=jnp.float64,
            )
            t0 = jnp.float64(0.0)
            kappa_a = 4.0
            v_norm = float(jnp.linalg.norm(v))
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)

            f_sqrt = lambda t: matrix_sqrtm(a_part + t * v)  # noqa: E731
            sq_id = lambda t: f_sqrt(t) @ f_sqrt(t)  # noqa: E731
            assert_forward_error(
                jax.jacfwd(sq_id)(t0), v, condition=kappa_a, what="noncomm sqrt d1"
            )
            assert (
                float(jnp.linalg.norm(jax.jacfwd(jax.jacfwd(sq_id))(t0)))
                <= 30.0 * (kappa_a**2) * (v_norm**2) * u_64
            )
            assert (
                float(jnp.linalg.norm(jax.jacfwd(jax.jacfwd(jax.jacfwd(sq_id)))(t0)))
                <= 30.0 * (kappa_a**3) * (v_norm**3) * u_64
            )

            f_log = lambda t: matrix_log_spd(a_part + t * v)  # noqa: E731
            exp_id = lambda t: jax.scipy.linalg.expm(f_log(t))  # noqa: E731
            assert_forward_error(
                jax.jacfwd(exp_id)(t0), v, condition=kappa_a**2, what="noncomm log d1"
            )
            assert (
                float(jnp.linalg.norm(jax.jacfwd(jax.jacfwd(exp_id))(t0)))
                <= 30.0 * (kappa_a**3) * (v_norm**2) * u_64
            )
            assert (
                float(jnp.linalg.norm(jax.jacfwd(jax.jacfwd(jax.jacfwd(exp_id)))(t0)))
                <= 30.0 * (kappa_a**4) * (v_norm**3) * u_64
            )
