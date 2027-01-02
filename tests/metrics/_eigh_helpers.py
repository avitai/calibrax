"""Shared helpers for testing zero-matrix ``eigh`` safety on CPU and GPU."""

from __future__ import annotations

import gc
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.extend.core import Jaxpr, Literal, Var


def eval_with_poison_zero_eigh(
    fn: Callable[..., jax.Array], *args: jax.Array
) -> tuple[jax.Array, int]:
    """Evaluate ``fn(*args)`` through its jaxpr, returning NaN from ``eigh`` on zero triangles.

    Reproduces cuSOLVER 11.7.5.82 ``syevd`` uninitialized-workspace NaN behavior on CPU so tests
    can confirm that no all-zero read triangle ever reaches the backend ``eigh`` primitive.
    """
    closed = jax.make_jaxpr(fn)(*args)
    eigh_calls = 0

    def _eval(jaxpr: Jaxpr, consts: list[object], invals: list[object]) -> list[object]:
        nonlocal eigh_calls
        env: dict[Var, object] = dict(zip(jaxpr.constvars, consts, strict=True))
        env.update(zip(jaxpr.invars, invals, strict=True))

        def _read(atom: Var | Literal) -> object:
            return atom.val if isinstance(atom, Literal) else env[atom]

        for eqn in jaxpr.eqns:
            vals = [_read(atom) for atom in eqn.invars]
            if eqn.primitive.name in ("jit", "pjit"):
                nested = eqn.params["jaxpr"]
                out = _eval(nested.jaxpr, list(nested.consts), vals)
            elif eqn.primitive.name == "eigh":
                eigh_calls += 1
                mat = jnp.asarray(vals[0])
                lower = eqn.params.get("lower", True)
                triangle = jnp.tril(mat) if lower else jnp.triu(mat)
                is_zero = jnp.all(
                    triangle == jnp.zeros((), dtype=mat.dtype),
                    axis=(-2, -1),
                    keepdims=True,
                )
                vecs, eigvals = eqn.primitive.bind(*vals, **eqn.params)
                out = [
                    jnp.where(is_zero, jnp.nan, vecs),
                    jnp.where(is_zero[..., 0], jnp.nan, eigvals),
                ]
            else:
                res = eqn.primitive.bind(*vals, **eqn.params)
                out = list(res) if eqn.primitive.multiple_results else [res]
            for var, val in zip(eqn.outvars, out, strict=True):
                env[var] = val
        return [_read(atom) for atom in jaxpr.outvars]

    outputs = _eval(closed.jaxpr, list(closed.consts), list(args))
    return jnp.asarray(outputs[0]), eigh_calls


def poison_gpu_allocator_with_nans() -> None:
    """Fill GPU allocator buckets with NaN arrays of varied sizes and release them."""
    buffers: list[jax.Array] = []
    for n in (8, 16, 20, 32, 40, 64, 128, 256, 512, 1024):
        buffers.append(jnp.full((n, n), jnp.nan, dtype=jnp.float32))
        buffers.append(jnp.full((4, n, n), jnp.nan, dtype=jnp.float32))
    buffers.append(jnp.full((1 << 20,), jnp.nan, dtype=jnp.float32))
    for buf in buffers:
        buf.block_until_ready()
    buffers.clear()
    gc.collect()
