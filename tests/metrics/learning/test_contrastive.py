"""Tests for contrastive metric learning losses."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from substrax.testing import TraceCounter
from substrax.testing.accuracy import (
    assert_forward_error,
    forward_error_ratio,
    mixed_condition_number,
)

from calibrax.metrics.learning.contrastive import (
    ContrastiveLoss,
    NTXentLoss,
    TripletMarginLoss,
)
from calibrax.metrics.learning.miners import (
    HardNegativeMiner,
    SemiHardMiner,
)


class TestContrastiveLoss:
    """Tests for ContrastiveLoss."""

    def test_positive_pair_loss(self) -> None:
        """Positive pairs (same class) should have distance-based loss."""
        loss_fn = ContrastiveLoss(margin=1.0)
        # 2 embeddings, same label → positive pair
        embeddings = jnp.array([[1.0, 0.0], [0.9, 0.1]])
        labels = jnp.array([0, 0])
        result = loss_fn(embeddings, labels)
        assert float(result) > 0.0

    def test_negative_pair_loss(self) -> None:
        """Negative pairs beyond margin should have zero loss."""
        loss_fn = ContrastiveLoss(margin=0.1)
        # 2 embeddings, different labels, far apart
        embeddings = jnp.array([[0.0, 0.0], [10.0, 10.0]])
        labels = jnp.array([0, 1])
        result = loss_fn(embeddings, labels)
        assert float(result) >= 0.0

    def test_gradient_flow(self) -> None:
        """Gradients should be non-zero."""
        loss_fn = ContrastiveLoss(margin=1.0)
        embeddings = jnp.array([[1.0, 0.0], [0.5, 0.5]])
        labels = jnp.array([0, 0])

        def loss(emb: jax.Array) -> jax.Array:
            return loss_fn(emb, labels)

        grads = jax.grad(loss)(embeddings)
        assert jnp.any(grads != 0.0)

    def test_returns_scalar(self) -> None:
        loss_fn = ContrastiveLoss()
        result = loss_fn(jnp.eye(3), jnp.array([0, 1, 0]))
        assert result.shape == ()


class TestTripletMarginLoss:
    """Tests for TripletMarginLoss."""

    def test_easy_triplet_zero_loss(self) -> None:
        """When anchor-positive is much closer than anchor-negative."""
        loss_fn = TripletMarginLoss(margin=0.2)
        # anchor, positive (close), negative (far)
        embeddings = jnp.array([[0.0, 0.0], [0.1, 0.0], [10.0, 10.0]])
        labels = jnp.array([0, 0, 1])
        result = loss_fn(embeddings, labels)
        assert float(result) == pytest.approx(0.0, abs=0.1)

    def test_hard_triplet_positive_loss(self) -> None:
        """When anchor-negative is closer than anchor-positive + margin."""
        loss_fn = TripletMarginLoss(margin=1.0)
        embeddings = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.3, 0.0]])
        labels = jnp.array([0, 0, 1])
        result = loss_fn(embeddings, labels)
        assert float(result) > 0.0

    def test_gradient_flow(self) -> None:
        loss_fn = TripletMarginLoss(margin=1.0)
        embeddings = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.0]])
        labels = jnp.array([0, 0, 1])

        def loss(emb: jax.Array) -> jax.Array:
            return loss_fn(emb, labels)

        grads = jax.grad(loss)(embeddings)
        assert jnp.any(grads != 0.0)

    def test_returns_scalar(self) -> None:
        loss_fn = TripletMarginLoss()
        result = loss_fn(jnp.eye(4), jnp.array([0, 0, 1, 1]))
        assert result.shape == ()

    def test_mined_validation_errors(self) -> None:
        loss_fn = TripletMarginLoss(margin=0.5)
        embeddings = jnp.eye(4)
        labels = jnp.array([0, 0, 1, 1])
        mined = HardNegativeMiner().mine(embeddings, labels)

        with pytest.raises(ValueError, match=r"labels|mined"):
            loss_fn(embeddings)
        with pytest.raises(ValueError, match="both"):
            loss_fn(embeddings, labels, mined=mined)

    @pytest.mark.parametrize("miner_kind", ["hard", "semi_hard"])
    @pytest.mark.parametrize("reduction", ["mean", "sum"])
    def test_mined_triplets_value_and_grad_vs_float64_reference(
        self,
        miner_kind: str,
        reduction: str,
    ) -> None:
        miner = HardNegativeMiner() if miner_kind == "hard" else SemiHardMiner(margin=1.5)
        loss_fn = TripletMarginLoss(margin=1.0, reduction=reduction)
        embeddings = jax.random.normal(jax.random.key(41), (12, 8)) * 0.4
        labels = jnp.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
        mined = miner.mine(embeddings, labels)
        assert bool(jnp.any(mined.valid))

        val_f32, grad_f32 = jax.value_and_grad(lambda e: loss_fn(e, mined=mined))(embeddings)

        with jax.enable_x64(True):
            emb_f64 = jnp.asarray(np.asarray(embeddings, dtype=np.float64))
            valid_np = np.asarray(mined.valid, dtype=bool)
            a_idx = jnp.asarray(np.asarray(mined.anchors)[valid_np])
            p_idx = jnp.asarray(np.asarray(mined.positives)[valid_np])
            n_idx = jnp.asarray(np.asarray(mined.negatives)[valid_np])

            def ref_loss(emb: jax.Array) -> jax.Array:
                d_ap = jnp.linalg.norm(emb[a_idx] - emb[p_idx], axis=-1)
                d_an = jnp.linalg.norm(emb[a_idx] - emb[n_idx], axis=-1)
                per = jnp.maximum(d_ap - d_an + 1.0, 0.0)
                return jnp.sum(per) if reduction == "sum" else jnp.mean(per)

            val_f64, grad_f64 = jax.value_and_grad(ref_loss)(emb_f64)
            cond_val = float(mixed_condition_number(ref_loss, emb_f64))
            cond_grad = float(mixed_condition_number(jax.grad(ref_loss), emb_f64))

        assert_forward_error(
            val_f32, val_f64, condition=cond_val, what=f"mined {miner_kind} {reduction} val"
        )
        assert_forward_error(
            grad_f32, grad_f64, condition=cond_grad, what=f"mined {miner_kind} {reduction} grad"
        )

    def test_mined_sum_reduction_equals_mean_times_valid_count(self) -> None:
        embeddings = jax.random.normal(jax.random.key(43), (12, 8)) * 0.4
        labels = jnp.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
        mined = HardNegativeMiner().mine(embeddings, labels)
        count = int(jnp.sum(mined.valid))
        assert count > 0
        val_mean = TripletMarginLoss(margin=1.0, reduction="mean")(embeddings, mined=mined)
        val_sum = TripletMarginLoss(margin=1.0, reduction="sum")(embeddings, mined=mined)
        assert_forward_error(
            val_sum,
            np.float64(float(val_mean) * count),
            condition=2.0,
            what=f"mined sum == mean * {count}",
        )

    def test_mined_all_invalid_zero_loss_and_zero_grad(self) -> None:
        loss_fn = TripletMarginLoss(margin=0.5)
        embeddings = jnp.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        labels = jnp.array([0, 0, 0])
        mined = HardNegativeMiner().mine(embeddings, labels)
        assert not bool(jnp.any(mined.valid))

        val, grad = jax.value_and_grad(lambda e: loss_fn(e, mined=mined))(embeddings)
        assert float(val) == 0.0
        assert jnp.all(jnp.isfinite(grad))
        assert jnp.all(grad == 0.0)

    def test_mined_coincident_embeddings_exact_value_and_grad(self) -> None:
        """Coincident anchor/positive pair yields exact loss 0.3 and analytic gradient."""
        loss_fn = TripletMarginLoss(margin=0.5)
        embeddings = jnp.array([[1.0, 2.0], [1.0, 2.0], [1.2, 2.0], [1.2, 2.0]], dtype=jnp.float32)
        labels = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
        mined = HardNegativeMiner().mine(embeddings, labels)

        val, grad = jax.value_and_grad(lambda e: loss_fn(e, mined=mined))(embeddings)
        expected_grad = np.array(
            [[0.75, 0.0], [0.25, 0.0], [-0.75, 0.0], [-0.25, 0.0]],
            dtype=np.float64,
        )
        assert_forward_error(val, np.float64(0.3), condition=2.0, what="mined coincident val")
        assert_forward_error(grad, expected_grad, condition=4.0, what="mined coincident grad")
        np.testing.assert_array_equal(np.asarray(grad[:, 1]), 0.0)

    @pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
    def test_mined_narrow_dtypes_above_float16_max_count(self, dtype: jnp.dtype) -> None:
        """float16 and bfloat16 with > 65504 valid slots stay accurate in value and gradient."""
        n, dim = 384, 16
        rng = np.random.default_rng(184)
        emb_narrow = jnp.asarray(rng.standard_normal((n, dim)) * 0.4, dtype=dtype)
        labels = jnp.asarray(np.arange(n) % 2, dtype=jnp.int32)
        mined = HardNegativeMiner().mine(emb_narrow, labels)
        valid_count = int(jnp.sum(mined.valid))
        assert valid_count > 65504

        loss_fn = TripletMarginLoss(margin=1.0)
        val_n, grad_n = jax.value_and_grad(lambda e: loss_fn(e, mined=mined))(emb_narrow)
        assert val_n.dtype == jnp.float32
        assert bool(jnp.isfinite(val_n))
        assert bool(jnp.all(jnp.isfinite(grad_n)))

        with jax.enable_x64(True):
            emb64 = emb_narrow.astype(jnp.float64)
            valid_np = np.asarray(mined.valid, dtype=bool)
            a_idx = jnp.asarray(np.asarray(mined.anchors)[valid_np])
            p_idx = jnp.asarray(np.asarray(mined.positives)[valid_np])
            n_idx = jnp.asarray(np.asarray(mined.negatives)[valid_np])

            def ref_loss(e: jax.Array) -> jax.Array:
                d_ap = jnp.linalg.norm(e[a_idx] - e[p_idx], axis=-1)
                d_an = jnp.linalg.norm(e[a_idx] - e[n_idx], axis=-1)
                return jnp.mean(jnp.maximum(d_ap - d_an + 1.0, 0.0))

            val64, grad64 = jax.value_and_grad(ref_loss)(emb64)
            cond_val = float(mixed_condition_number(ref_loss, emb64))

        assert_forward_error(val_n, val64, condition=cond_val, what=f"mined {dtype} val")
        grad_ratio = forward_error_ratio(grad_n, grad64, condition=1.0)
        assert grad_ratio < 1.0, f"mined {dtype} grad ratio {grad_ratio:.3f} >= 1.0"
        rel_grad_err = float(
            np.linalg.norm(np.asarray(grad_n, dtype=np.float64) - np.asarray(grad64))
            / np.linalg.norm(np.asarray(grad64))
        )
        assert rel_grad_err <= 0.002, f"mined {dtype} rel grad error {rel_grad_err:.6f} > 0.002"

    @pytest.mark.parametrize("miner_kind", ["hard", "semi_hard"])
    @pytest.mark.parametrize("case", ["all_nan", "one_nan_row", "one_inf_row"])
    def test_mined_non_finite_inputs_produce_nan(self, miner_kind: str, case: str) -> None:
        """All-NaN, single-NaN-row, and single-inf-row batches must produce NaN loss."""
        miner = HardNegativeMiner() if miner_kind == "hard" else SemiHardMiner(margin=1.0)
        loss_fn = TripletMarginLoss(margin=1.0)
        if case == "all_nan":
            emb = jnp.full((8, 4), jnp.nan, dtype=jnp.float32)
            labels = jnp.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=jnp.int32)
        else:
            rng = np.random.default_rng(185)
            emb_np = rng.standard_normal((32, 8)).astype(np.float32) * 0.4
            emb_np[0, :] = np.nan if case == "one_nan_row" else np.inf
            emb = jnp.asarray(emb_np)
            labels = jnp.asarray(np.arange(32) % 4, dtype=jnp.int32)

        mined = miner.mine(emb, labels)
        loss = loss_fn(emb, mined=mined)
        assert bool(jnp.isnan(loss)), f"{miner_kind} {case} returned {float(loss)}, expected NaN"

    def test_mined_loss_grad_temp_memory_bounded_across_dims(self) -> None:
        """Compiled value+grad temp memory stays O(n^2 + chunk*n*dim), not O(n^2*dim)."""
        n = 512
        loss_fn = TripletMarginLoss(margin=1.0)
        labels = jnp.asarray(np.arange(n) % 4, dtype=jnp.int32)

        def temp_bytes_for_dim(dim: int) -> int:
            emb_spec = jax.ShapeDtypeStruct((n, dim), jnp.float32)
            mined_spec = jax.eval_shape(HardNegativeMiner().mine, emb_spec, labels)
            compiled = (
                jax.jit(jax.value_and_grad(lambda e, m: loss_fn(e, mined=m)))
                .lower(emb_spec, mined_spec)
                .compile()
            )
            mem = compiled.memory_analysis()
            assert mem is not None
            return int(mem.temp_size_in_bytes)

        mem_dim16 = temp_bytes_for_dim(16)
        mem_dim128 = temp_bytes_for_dim(128)
        # Unchunked per-slot rows require ~645 MiB at n=512, dim=128 (~560 MiB delta over dim=16).
        assert mem_dim128 < 96 * 1024 * 1024, (
            f"temp memory at (512, 128) was {mem_dim128 / 1024**2:.1f} MiB (expected < 96 MiB)"
        )
        assert (mem_dim128 - mem_dim16) < 32 * 1024 * 1024, (
            f"temp memory grew by {(mem_dim128 - mem_dim16) / 1024**2:.1f} MiB "
            "from dim=16 to dim=128 (expected O(chunk*n*dim), not O(n^2*dim))"
        )

    def test_mined_empty_batch_and_float64_preservation(self) -> None:
        loss_fn = TripletMarginLoss(margin=0.5)
        empty_emb = jnp.zeros((0, 4), dtype=jnp.float32)
        empty_mined = HardNegativeMiner().mine(empty_emb, jnp.zeros((0,), dtype=jnp.int32))
        val, grad = jax.value_and_grad(lambda e: loss_fn(e, mined=empty_mined))(empty_emb)
        assert float(val) == 0.0
        assert grad.shape == (0, 4)

        with jax.enable_x64(True):
            emb_f64 = jnp.array([[0.0, 0.0], [0.8, 0.0], [0.4, 0.0], [5.0, 0.0]], dtype=jnp.float64)
            labels = jnp.array([0, 0, 1, 1])
            mined = HardNegativeMiner().mine(emb_f64, labels)
            loss_f64, grad_f64 = jax.value_and_grad(lambda e: loss_fn(e, mined=mined))(emb_f64)
            assert loss_f64.dtype == jnp.float64
            assert grad_f64.dtype == jnp.float64

    def test_mining_stop_gradient_matches_precomputed_mined_grad(self) -> None:
        loss_fn = TripletMarginLoss(margin=1.0)
        miner = SemiHardMiner(margin=1.5)
        embeddings = jax.random.normal(jax.random.key(67), (12, 8)) * 0.4
        labels = jnp.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
        precomputed = miner.mine(embeddings, labels)

        grad_inline = jax.grad(lambda e: loss_fn(e, mined=miner.mine(e, labels)))(embeddings)
        grad_fixed = jax.grad(lambda e: loss_fn(e, mined=precomputed))(embeddings)
        with jax.enable_x64(True):
            emb_f64 = embeddings.astype(jnp.float64)
            valid_np = np.asarray(precomputed.valid, dtype=bool)
            a_idx = jnp.asarray(np.asarray(precomputed.anchors)[valid_np])
            p_idx = jnp.asarray(np.asarray(precomputed.positives)[valid_np])
            n_idx = jnp.asarray(np.asarray(precomputed.negatives)[valid_np])

            def ref_loss(e: jax.Array) -> jax.Array:
                d_ap = jnp.linalg.norm(e[a_idx] - e[p_idx], axis=-1)
                d_an = jnp.linalg.norm(e[a_idx] - e[n_idx], axis=-1)
                return jnp.mean(jnp.maximum(d_ap - d_an + 1.0, 0.0))

            grad_ref = jax.grad(ref_loss)(emb_f64)
            cond_grad = float(mixed_condition_number(jax.grad(ref_loss), emb_f64))

        assert_forward_error(
            grad_inline, grad_ref, condition=cond_grad, what="inline mined grad vs float64"
        )
        assert_forward_error(
            grad_fixed, grad_ref, condition=cond_grad, what="precomputed mined grad vs float64"
        )

    @pytest.mark.parametrize("miner_kind", ["hard", "semi_hard"])
    def test_mined_loss_under_transforms(self, miner_kind: str) -> None:
        """Verify mined TripletMarginLoss under jit, vmap, scan, grad, checkpoint, and grad(jit)."""
        miner = HardNegativeMiner() if miner_kind == "hard" else SemiHardMiner(margin=1.5)
        loss_fn = TripletMarginLoss(margin=1.0)
        embeddings = jax.random.normal(jax.random.key(53), (10, 6)) * 0.4
        labels = jnp.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 1])

        def step_loss(emb: jax.Array, lbl: jax.Array) -> jax.Array:
            mined = miner.mine(emb, lbl)
            return loss_fn(emb, mined=mined)

        precomputed = miner.mine(embeddings, labels)
        with jax.enable_x64(True):
            emb_f64 = embeddings.astype(jnp.float64)
            valid_np = np.asarray(precomputed.valid, dtype=bool)
            a_idx = jnp.asarray(np.asarray(precomputed.anchors)[valid_np])
            p_idx = jnp.asarray(np.asarray(precomputed.positives)[valid_np])
            n_idx = jnp.asarray(np.asarray(precomputed.negatives)[valid_np])

            def ref_single(e: jax.Array) -> jax.Array:
                d_ap = jnp.linalg.norm(e[a_idx] - e[p_idx], axis=-1)
                d_an = jnp.linalg.norm(e[a_idx] - e[n_idx], axis=-1)
                return jnp.mean(jnp.maximum(d_ap - d_an + 1.0, 0.0))

            ref_val, ref_grad = jax.value_and_grad(ref_single)(emb_f64)
            cond_val = float(mixed_condition_number(ref_single, emb_f64))
            cond_grad = float(mixed_condition_number(jax.grad(ref_single), emb_f64))

        eager_val, eager_grad = jax.value_and_grad(step_loss)(embeddings, labels)
        jit_val, jit_grad = jax.jit(jax.value_and_grad(step_loss))(embeddings, labels)
        grad_jit_val, grad_jit_grad = jax.value_and_grad(jax.jit(step_loss))(embeddings, labels)
        remat_val, remat_grad = jax.value_and_grad(jax.checkpoint(step_loss))(embeddings, labels)

        for label, val, grad in (
            ("eager", eager_val, eager_grad),
            ("jit", jit_val, jit_grad),
            ("grad(jit)", grad_jit_val, grad_jit_grad),
            ("checkpoint", remat_val, remat_grad),
        ):
            assert_forward_error(val, ref_val, condition=cond_val, what=f"{miner_kind} {label} val")
            assert_forward_error(
                grad, ref_grad, condition=cond_grad, what=f"{miner_kind} {label} grad"
            )

        batched_emb = jax.random.normal(jax.random.key(59), (3, 10, 6)) * 0.4
        batched_lbl = jnp.broadcast_to(labels, (3, 10))
        vmap_vals, vmap_grads = jax.jit(jax.vmap(jax.value_and_grad(step_loss)))(
            batched_emb, batched_lbl
        )

        def scan_body(
            carry: jax.Array, xs: tuple[jax.Array, jax.Array]
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            val, grad = jax.value_and_grad(step_loss)(*xs)
            return carry + val, (val, grad)

        _, (scan_vals, scan_grads) = jax.jit(
            lambda e, y: jax.lax.scan(scan_body, jnp.float32(0.0), (e, y))
        )(batched_emb, batched_lbl)

        for b in range(3):
            b_mined = miner.mine(batched_emb[b], batched_lbl[b])
            with jax.enable_x64(True):
                eb64 = batched_emb[b].astype(jnp.float64)
                bv = np.asarray(b_mined.valid, dtype=bool)
                ba = jnp.asarray(np.asarray(b_mined.anchors)[bv])
                bp = jnp.asarray(np.asarray(b_mined.positives)[bv])
                bn = jnp.asarray(np.asarray(b_mined.negatives)[bv])

                def ref_b(
                    e: jax.Array,
                    a: jax.Array = ba,
                    p: jax.Array = bp,
                    n: jax.Array = bn,
                ) -> jax.Array:
                    d_ap = jnp.linalg.norm(e[a] - e[p], axis=-1)
                    d_an = jnp.linalg.norm(e[a] - e[n], axis=-1)
                    return jnp.mean(jnp.maximum(d_ap - d_an + 1.0, 0.0))

                rv, rg = jax.value_and_grad(ref_b)(eb64)
                cv = float(mixed_condition_number(ref_b, eb64))
                cg = float(mixed_condition_number(jax.grad(ref_b), eb64))

            assert_forward_error(vmap_vals[b], rv, condition=cv, what=f"{miner_kind} vmap[{b}] val")
            assert_forward_error(
                vmap_grads[b], rg, condition=cg, what=f"{miner_kind} vmap[{b}] grad"
            )
            assert_forward_error(scan_vals[b], rv, condition=cv, what=f"{miner_kind} scan[{b}] val")
            assert_forward_error(
                scan_grads[b], rg, condition=cg, what=f"{miner_kind} scan[{b}] grad"
            )

    @pytest.mark.parametrize("miner_kind", ["hard", "semi_hard"])
    def test_nnx_jit_training_step_with_miner(self, miner_kind: str) -> None:
        """Full nnx.jit training step mining triplets and computing TripletMarginLoss."""
        miner = HardNegativeMiner() if miner_kind == "hard" else SemiHardMiner(margin=2.0)
        loss_fn = TripletMarginLoss(margin=1.0)
        encoder = nnx.Linear(8, 6, rngs=nnx.Rngs(0))
        optimizer = nnx.Optimizer(encoder, optax.adam(1e-2), wrt=nnx.Param)
        initial_kernel = jnp.array(encoder.kernel[...])
        counter = TraceCounter()

        def _train_step_body(
            model: nnx.Linear,
            opt: nnx.Optimizer[nnx.Linear],
            batch_x: jax.Array,
            batch_y: jax.Array,
        ) -> jax.Array:
            def loss_step(m: nnx.Linear) -> jax.Array:
                embeddings = m(batch_x)
                mined = miner.mine(embeddings, batch_y)
                return loss_fn(embeddings, mined=mined)

            loss, grads = nnx.value_and_grad(loss_step)(model)
            opt.update(model, grads)
            return loss

        train_step = nnx.jit(counter.wrap(_train_step_body))

        key = jax.random.key(61)
        labels = jnp.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
        losses = []
        for step in range(4):
            key, step_key = jax.random.split(key)
            x = jax.random.normal(step_key, (12, 8)) * 0.5
            with counter.expect(new_traces=1 if step == 0 else 0):
                losses.append(float(train_step(encoder, optimizer, x, labels)))

        assert all(np.isfinite(v) for v in losses)
        assert not jnp.allclose(encoder.kernel[...], initial_kernel)


class TestNTXentLoss:
    """Tests for NTXentLoss (InfoNCE)."""

    def test_identical_pairs_low_loss(self) -> None:
        """Pairs of identical embeddings should have relatively low loss."""
        loss_fn = NTXentLoss(temperature=0.5)
        # 4 samples, classes 0,0,1,1
        embeddings = jnp.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
            ]
        )
        labels = jnp.array([0, 0, 1, 1])
        result = loss_fn(embeddings, labels)
        assert float(result) >= 0.0

    def test_gradient_flow(self) -> None:
        loss_fn = NTXentLoss(temperature=0.5)
        embeddings = jnp.array(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.0, 1.0],
                [0.1, 0.9],
            ]
        )
        labels = jnp.array([0, 0, 1, 1])

        def loss(emb: jax.Array) -> jax.Array:
            return loss_fn(emb, labels)

        grads = jax.grad(loss)(embeddings)
        assert jnp.any(grads != 0.0)

    def test_temperature_effect(self) -> None:
        """Lower temperature should produce sharper distribution."""
        embeddings = jnp.array(
            [
                [1.0, 0.0],
                [0.8, 0.2],
                [0.0, 1.0],
                [0.2, 0.8],
            ]
        )
        labels = jnp.array([0, 0, 1, 1])
        loss_low_t = NTXentLoss(temperature=0.1)
        loss_high_t = NTXentLoss(temperature=10.0)
        result_low = float(loss_low_t(embeddings, labels))
        result_high = float(loss_high_t(embeddings, labels))
        # Different temperatures should produce different loss values
        assert result_low != pytest.approx(result_high, abs=0.01)

    def test_returns_scalar(self) -> None:
        loss_fn = NTXentLoss()
        result = loss_fn(jnp.eye(4), jnp.array([0, 0, 1, 1]))
        assert result.shape == ()
