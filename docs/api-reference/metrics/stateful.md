# calibrax.metrics.stateful

Stateful metric primitives and base classes (Tier 1 and Tier 2):

- **Streaming Sufficient Statistics (Tier 1 JAX/NNX):** `MomentsState`,
  `CovarianceState`, `StreamingMoments`, `StreamingCovariance`,
  `MeanAccumulator`, and pure functional batch/merge primitives
  (`moments_from_batch`, `covariance_from_batch`, `merge_moments`,
  `merge_covariance`, `tree_merge_moments`, `tree_merge_covariance`,
  `moments_summary`, `covariance_summary`) implementing Pebay (2016)
  weighted arbitrary-order central moments and cross-covariance with
  `jax.shard_map` tree-reduction support.
- **Frozen Backbone & Learned Metrics:** `FrozenBackboneMetric` provides the
  accumulate-then-compute pattern for metrics requiring a pre-trained feature
  extractor (e.g., FID, BERTScore); `LearnedMetric` extends it with trainable
  calibration weights (e.g., LPIPS).

::: calibrax.metrics.stateful
    options:
      show_source: false
      show_root_heading: false
      members_order: source
      docstring_style: google
      show_signature_annotations: true

!!! note "Plugin Implementations"

    Concrete implementations live in `calibrax.metrics.plugins`:

    - **Image** (FID, InceptionScore, LPIPS): `uv pip install "calibrax[image]"`
    - **Text** (BERTScore): `uv pip install "calibrax[text]"`

    See [Image Metrics](image.md) and [Text Metrics](text.md) for details.
