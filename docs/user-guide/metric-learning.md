# Metric Learning

Tier 3 losses train the *embedding space itself*. They are differentiable
loss functions that work with `jax.grad()` for end-to-end training.

All losses follow the same interface:

```python
from calibrax.metrics.learning import ContrastiveLoss

loss_fn = ContrastiveLoss(margin=1.0)
loss = loss_fn(embeddings, labels)  # Returns a differentiable JAX scalar
```

## Contrastive Losses

### ContrastiveLoss

Pair-based loss with a margin. Pulls same-class pairs together and pushes
different-class pairs apart. Pairwise Euclidean distances scale the batch once
by a shared power of two (`substrax.math.pow2_divisor`) and evaluate
`substrax.math.safe_norm` over 64-row chunks (no additive epsilon floor, exact
`0.0` distance and zero gradient at coincident points; two points about `1e-22`
times closer together than the largest entry in the batch flush to `0` on CPU
because the scaled squared difference underflows). Distances are scaled by a
power of two before squaring and reducing so extreme embedding scales do not
overflow or underflow.

$$
L = y \cdot d^2 + (1-y) \cdot \max(0,\, m - d)^2
$$

```python
from calibrax.metrics.learning import ContrastiveLoss

loss_fn = ContrastiveLoss(margin=1.0)
loss = loss_fn(embeddings, labels)
```

### TripletMarginLoss

Evaluates `(anchor, positive, negative)` triplets from the batch using
chunked whole-batch power-of-two scaled Euclidean distances
(`substrax.math.pow2_divisor` with `substrax.math.safe_norm`), either over
all valid triplets given `labels` or over a pre-mined `MinedIndices` pytree.

$$
L = \max(0,\, d(a, p) - d(a, n) + m)
$$

```python
from calibrax.metrics.learning import HardNegativeMiner, TripletMarginLoss

loss_fn = TripletMarginLoss(margin=0.2)
loss = loss_fn(embeddings, labels)

# Or evaluate only mined triplets inside a compiled step
mined = HardNegativeMiner().mine(embeddings, labels)
mined_loss = loss_fn(embeddings, mined=mined)
```

### NTXentLoss (InfoNCE)

Temperature-scaled softmax cross-entropy on cosine similarities.
The standard loss for self-supervised contrastive learning (SimCLR, MoCo).

The log-denominator is computed directly over off-diagonal entries with
`jax.nn.logsumexp` (no self term in the row maximum and no additive epsilon
floor), keeping values and gradients accurate down to low temperatures such
as `0.01`. Anchors that have no same-class positive pair in the batch are
excluded from the reduction: `reduction="mean"` averages over anchors with at
least one positive pair, `reduction="sum"` sums over those anchors, and a
batch with no positive pairs returns `0.0` with zero gradient.

```python
from calibrax.metrics.learning import NTXentLoss

loss_fn = NTXentLoss(temperature=0.5)
loss = loss_fn(embeddings, labels)
```

## Angular Margin Losses

These losses add angular penalties in cosine space and maintain *learnable
weight matrices*. They are `nnx.Module` subclasses with trainable parameters.

### ArcFaceLoss

Additive angular margin: $\cos(\theta + m)$ for the target class, keeping
$\cos(\theta)$ untouched for other classes. The target-class angle is computed
with Kahan's unit-vector formula
$\theta = 2 \operatorname{atan2}(\|e - w_y\|_2, \|e + w_y\|_2)$ so gradients
stay accurate even as embeddings approach their class centres and remain finite
at exact alignment ($\theta = 0$) or opposition ($\theta = \pi$).

```python
import jax
import flax.nnx as nnx
from calibrax.metrics.learning import ArcFaceLoss

# Angular margin losses need embeddings matching embedding_dim
embeddings = jax.random.normal(jax.random.PRNGKey(0), (4, 128))
labels = jnp.array([0, 0, 1, 1])

loss_fn = ArcFaceLoss(
    num_classes=100,
    embedding_dim=128,
    margin=0.5,
    scale=64.0,
    rngs=nnx.Rngs(0),
)
loss = loss_fn(embeddings, labels)
```

### CosFaceLoss

Additive cosine margin: $\cos(\theta) - m$ for the target class.

```python
from calibrax.metrics.learning import CosFaceLoss

loss_fn = CosFaceLoss(
    num_classes=100,
    embedding_dim=128,
    margin=0.35,
    scale=64.0,
    rngs=nnx.Rngs(0),
)
loss = loss_fn(embeddings, labels)
```

## Proxy-Based Losses

Proxy methods learn *class-representative vectors* in embedding space.
$O(MC)$ complexity instead of $O(N^2)$ for pair-based methods, making them
practical for large class counts.

### ProxyNCALoss

Pushes each sample toward its class proxy and away from other proxies using
chunked whole-batch power-of-two scaled Euclidean distances
(`substrax.math.pow2_divisor` with `substrax.math.safe_norm` over 64-row chunks
via `substrax.control_flow.map_in_chunks`, with no additive epsilon floor):

```python
from calibrax.metrics.learning import ProxyNCALoss

loss_fn = ProxyNCALoss(
    num_classes=100,
    embedding_dim=128,
    rngs=nnx.Rngs(0),
)
loss = loss_fn(embeddings, labels)
```

### ProxyAnchorLoss

Aggregates positive and negative similarity terms with
`softplus(logsumexp(...))` for smooth hard mining without exponential overflow
at large `scale` values, returning `0.0` for empty class rows and averaging
over classes present in the batch:

```python
from calibrax.metrics.learning import ProxyAnchorLoss

loss_fn = ProxyAnchorLoss(
    num_classes=100,
    embedding_dim=128,
    margin=0.1,
    scale=32.0,
    rngs=nnx.Rngs(0),
)
loss = loss_fn(embeddings, labels)
```

## Miners

Miners identify informative triplets from a batch before passing them to a
loss function. Both miners compute chunked stop-gradient pairwise Euclidean distances via
the shared whole-batch power-of-two scaled helper
(`substrax.math.pow2_divisor` with `substrax.math.safe_norm` over 64-row
chunks via `substrax.control_flow.map_in_chunks`, promoting narrow floating
inputs via `substrax.math.working_float_dtype`) and return a fixed-shape
`MinedIndices` pytree so selection composes with `jax.jit`, `jax.vmap`,
`jax.lax.scan`, and `nnx.jit`. `SemiHardMiner` keeps pairs with non-finite distances valid so
downstream losses report `NaN` rather than hiding corrupt embeddings.

```python
import jax
from calibrax.metrics.learning import (
    HardNegativeMiner,
    SemiHardMiner,
    TripletMarginLoss,
)

# Hard negatives: closest sample from a different class
hard_miner = HardNegativeMiner()
indices = jax.jit(hard_miner.mine)(embeddings, labels)
# indices.anchors, indices.positives, indices.negatives, indices.valid

# Semi-hard: farther than positive but within margin (O(N^2 log N) time, O(N^2) memory)
semi_hard_miner = SemiHardMiner(margin=1.0)
indices = jax.jit(semi_hard_miner.mine)(embeddings, labels)

# Pass mined triplets directly to TripletMarginLoss
loss = TripletMarginLoss(margin=0.2)(embeddings, mined=indices)
```

`MinedIndices` is a frozen dataclass registered as a JAX pytree and Flax NNX
data type with `anchors`, `positives`, `negatives`, and boolean `valid` arrays
of fixed length `n * n` (one slot per `(anchor, positive)` pair in row-major
order). Slots where `valid` is `False` hold placeholder indices and are masked
out by `TripletMarginLoss`.

## Training Loop Integration

All Tier 3 losses return differentiable JAX arrays. Use `nnx.jit` and
`nnx.value_and_grad()` to compile mining and optimization into a single step:

```python
import flax.nnx as nnx
import optax
from calibrax.metrics.learning import HardNegativeMiner, TripletMarginLoss

# Simple encoder: Linear layer projecting to embedding space
encoder = nnx.Linear(128, 32, rngs=nnx.Rngs(0))
miner = HardNegativeMiner()
loss_fn = TripletMarginLoss(margin=0.2)
optimizer = nnx.Optimizer(encoder, optax.adam(1e-3), wrt=nnx.Param)

@nnx.jit
def train_step(encoder, optimizer, batch_x, batch_labels):
    def loss(encoder):
        embeddings = encoder(batch_x)
        mined = miner.mine(embeddings, batch_labels)
        return loss_fn(embeddings, mined=mined)

    value, grads = nnx.value_and_grad(loss, wrt=nnx.Param)(encoder)
    optimizer.update(encoder, grads)
    return value
```

For losses with trainable parameters (ArcFace, CosFace, ProxyNCA,
ProxyAnchor), include the loss module in the gradient computation so its
weights are jointly optimized:

```python
arcface = ArcFaceLoss(num_classes=100, embedding_dim=128, rngs=nnx.Rngs(1))

def train_step(encoder, arcface, optimizer, batch_x, batch_labels):
    def loss(encoder, arcface):
        return arcface(encoder(batch_x), batch_labels)

    grads = nnx.grad(loss)(encoder, arcface)
    optimizer.update(grads)
```

## Choosing a Loss

| Loss | Best for | Complexity |
|------|----------|-----------|
| ContrastiveLoss | Small batches, pairwise similarity | $O(N^2)$ |
| TripletMarginLoss | Baseline metric learning | $O(N^3)$ triplets |
| NTXentLoss | Self-supervised contrastive (SimCLR) | $O(N^2)$ |
| ArcFaceLoss | Face recognition, fine-grained classification | $O(NC)$ |
| CosFaceLoss | Similar to ArcFace, simpler margin | $O(NC)$ |
| ProxyNCALoss | Large class count, fast convergence | $O(MC)$ |
| ProxyAnchorLoss | Hardest mining with smooth gradients | $O(MC)$ |

Where $N$ = batch size, $C$ = number of classes, $M$ = number of proxies.

!!! tip "Reduction, Working Precision, and Matmul Precision"

    All `MetricLearningLoss` subclasses accept a `reduction` parameter
    (`"mean"` or `"sum"`) applied over active elements (upper-triangle pairs in
    `ContrastiveLoss`, valid triplets in `TripletMarginLoss`, and anchors with
    at least one positive pair in `NTXentLoss`). Default is `"mean"`. Narrow
    floating inputs (`bfloat16`, `float16`) are promoted to `float32` via
    `substrax.math.working_float_dtype` before computing element losses.
    Angular margin and proxy losses handle reduction internally. Every matrix
    product across the learning losses states `jax.lax.Precision.HIGHEST` so
    float32 gradients preserve full precision on GPU and TPU backends.

## Next Steps

<div class="grid cards" markdown>

-   **Stateful Metrics**

    ---

    Frozen backbone (Tier 1) and learned (Tier 2) metrics

    [:octicons-arrow-right-24: Stateful Metrics](stateful-metrics.md)

-   **Metric Composition**

    ---

    Group, weight, threshold, and track metrics

    [:octicons-arrow-right-24: Metric Composition](metric-composition.md)

</div>
