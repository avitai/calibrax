# Changelog

All notable changes to Calibrax are tracked here.

This project follows the spirit of [Keep a Changelog](https://keepachangelog.com/)
and uses semantic versioning while the public API stabilizes.

## [Unreleased]

### Added

- `calibrax.metrics.functional.audio.log_spectral_distance`: added short-time L2 log-spectral
  distance in decibels (dB) (Gray & Markel 1976), sharing the reflect-padded STFT magnitude helper
  and defaults (`n_fft=1024`, `hop_length=256`, `window="hann"`, `boundary="even"`, `padded=False`)
  with `spectral_convergence`, rescaling both waveforms per signal by `substrax.math.pow2_divisor`
  of their joint peak before STFT (avoiding FFT accumulation overflow near `finfo.max` in both
  metrics), clamping quiet bins symmetrically relative to the joint spectrogram peak
  (`10^(-top_db / 20)`, `top_db=80.0` dB, refusing `top_db` values whose floor falls below
  `finfo(dtype).tiny`), and using `substrax.math.scaled_norm` per-frame RMS so the metric is
  symmetric, scale-invariant, and differentiable at identical frames (registered under
  `domain="audio"` with `is_symmetric=True`) (#160).

### Fixed

- `calibrax.metrics.functional.classification`: prevented `int32` sample-count
  overflow with `x64` disabled in `cohen_kappa` (dividing each marginal by `n`
  before multiplying, `sum((row_sums / n) * (col_sums / n))`, avoiding `n * n`
  raising `OverflowError` above `46,340` samples) and in `matthews_corrcoef`
  (converting confusion-matrix counts to working floating-point dtype before
  multiplying, avoiding `int32` product overflow above `2**31` around `150,000`
  samples) (#177).
- `calibrax.metrics`: resolved working floating-point dtypes via
  `_promote_working_float` across 15 registered metrics
  (`grassmann_distance`, `ultrahyperbolic_distance`, `demographic_parity_ratio`,
  `disparate_impact_ratio`, `equal_opportunity_difference`,
  `equalized_odds_difference`, `inception_score` / `inception_score_per_split`,
  `graph_edit_distance_approx`, `shortest_path_distance`, `psnr`, `ms_ssim`,
  `mel_cepstral_distortion`, `perplexity`, `jaccard_distance`,
  `matthews_corrcoef`), `frechet_distance`, and `group_metric_breakdown` (plus
  optional `dtype` on `label_masks` and `label_membership`), delegated
  `recall_at_k` to `_expected_hits` with matching working dtype, and simplified
  `_promote_working_float` to call `substrax.math.working_float_dtype(*arrays)`
  directly so `float64` inputs stay `float64` under `jax.enable_x64(True)` while
  integer, boolean, `float16`, `bfloat16`, and `float32` inputs compute in
  `float32` without narrowing casts or silent upcasts; added direct
  `_promote_working_float` unit tests, registry-wide jaxpr narrowing, `float32`
  preservation (with stale-exclusion guard), transform composability, and
  `float64` `grassmann_distance` and `frechet_distance` accuracy tests (#177).
- `calibrax.metrics.learning`: fixed numerical accuracy, overflow, reduction, memory, and
  product-precision defects across the metric learning losses (#179):
  - `MetricLearningLoss` and `Reducer`: added optional masked reduction to `Reducer`, routed
    per-pair (`ContrastiveLoss`), per-triplet (`TripletMarginLoss`), and per-anchor
    (`NTXentLoss`) losses through `self._reducer(losses, mask=mask)` so `reduction="sum"` equals
    `reduction="mean"` times the counted elements (keeping power-of-two scaling around the
    reduction in `ContrastiveLoss`), and promoted narrow floating inputs (`bfloat16`, `float16`)
    to `substrax.math.working_float_dtype` before computing element losses.
  - `NTXentLoss`: replaced the manual self-inclusive row maximum and additive-epsilon logarithm
    with `jax.nn.logsumexp(sim_matrix, axis=1, where=not_self)` so low temperatures down to `0.01`
    stay accurate in value and gradient without `jnp.max` in the backward graph; excluded anchors
    without a positive pair from `"mean"` and `"sum"` reductions (returning `0.0` with zero
    gradient when no positive pairs exist or `batch_size < 2`).
  - `ArcFaceLoss`: computed the target-class angle via Kahan's unit-vector formula
    `2 * safe_atan2(scaled_norm(e - w_y), scaled_norm(e + w_y))` and replaced only the target
    class logit, preserving embedding-gradient accuracy down to angle `1e-4` from class centres
    with finite gradients at `0` and `pi`.
  - `ProxyAnchorLoss`: replaced `log(1 + sum(exp(...)) + 1e-8)` with overflow-free
    `softplus(logsumexp(...))` guarded for empty class rows so values and gradients stay finite
    and accurate up to `scale=1000` (including embeddings opposite to their proxies and
    unrepresented or single-class batches).
  - `ContrastiveLoss`, `TripletMarginLoss`, and `ProxyNCALoss`: shared a chunked
    `_pairwise_distances(x, y=None, *, chunk_size=64)` helper in `learning/_base.py` that scales
    the batch once with `substrax.math.pow2_divisor` and applies `substrax.math.safe_norm` over
    row chunks via `substrax.control_flow.map_in_chunks` (with power-of-two scaling before
    squaring in `ContrastiveLoss`), eliminating the `+ 1e-8` distance floor, bounding temporary
    memory on large batches/class counts, eliminating bias at small scales (`1e-6`), overflow at
    large scales (`1e18` to `1e20`), and non-zero distances at coincident points (pairs roughly
    `1e-22` times closer than the largest entry in the batch flush to `0` on CPU).
  - `NTXentLoss`, `ArcFaceLoss`, `CosFaceLoss`, and `ProxyAnchorLoss`: stated
    `precision=jax.lax.Precision.HIGHEST` on every matrix product and matched `one_hot` dtypes to
    the working dtype.
  - Added float64 accuracy, near-centre `ArcFaceLoss`, `reduction="sum"`, `bfloat16` promotion,
    chunked pairwise-distance memory, missing-positive/empty-row, jaxpr product-precision, and
    JAX/NNX transform (`jit`, `vmap`, `scan`, `checkpoint`, `nnx.jit`, and gradients) conformance
    tests in `tests/metrics/learning/test_learning_conformance.py`, and updated the metric learning
    guide and example.
- `calibrax.metrics`: adopted `substrax.math.singular_values` in `frechet_feature_distance` and
  `grassmann_distance` (`_principal_angles`, `_column_rank`, and the singular-value cosine step of
  `_ye_lim_distance`) so CUDA and ROCm exports avoid cuSOLVER `gesvdj`, and routed
  `spectral_distance`, `graph_edit_distance_approx`, and `vendi_score` through zero-matrix-safe
  `substrax.math.eigh` so all-zero matrices larger than `32 x 32` cannot read uninitialized
  cuSOLVER workspace memory on CUDA 12; added a registry-wide CUDA StableHLO export check for
  `gesvdj` absence (value and gradient) with a positive control, CPU zero-triangle `eigh`
  poison tests, GPU allocator-poison tests for 40-node empty graphs and 40x40 zero similarity
  matrices, and `jit`/`vmap`/`scan`/`checkpoint`/`grad(jit)` float64 accuracy tests (#169).
- `calibrax.metrics.functional.text`: fixed `rouge_l` to return the balanced LCS F1 score
  `2 * P * R / (P + R)` (computed directly as `2 * lcs_len / (m + n)` with exact `0.0` when
  no common subsequence exists and no added epsilon, following Lin 2004 with `beta = 1`) instead
  of weighting by `beta = recall / precision`, updated the `rouge_l` docstring, and widened token
  sequence annotations across `bleu`, `rouge_n`, `rouge_l`, and `distinct_n` from `list[str]` to
  `Sequence[Hashable]` so integer token IDs type-check while `bleu` continues to reject a bare
  string as `references` (#180).
- `calibrax.metrics`: stated `precision=jax.lax.Precision.HIGHEST` on every inexact matrix
  product, contraction, and convolution across all 23 affected registered metrics, their custom
  differentiation rules (`divergence.py`, `_unbalanced_sinkhorn.py`), non-default branches
  (`mahalanobis_distance` with `precision_matrix`, `frechet_distance`, `grassmann_distance`
  with `rank_deficient="ye_lim"`), and plugin metrics (`LPIPSMetric`, `BERTScoreMetric`), and
  adopted `substrax.math.qr` in `frechet_feature_distance` and `grassmann_distance` (raising
  `substrax` to `>=0.1.57,<0.1.58`) so first and higher-order QR derivatives retain full
  float32 precision on GPU and TPU backends under `grad(jit(f))`, `grad(checkpoint(f))`, and
  `lax.scan`; updated the `frechet_feature_distance` docstring to note trace-subtraction
  conditioning when feature sets are close, updated three `TestSinkhornPlan` tests and
  documented small-regularization `threshold=None` rounding in `sinkhorn_plan`, and added a
  registry-wide value, `grad(f)`, and `grad(jit(f))` jaxpr product-precision conformance test
  in `tests/metrics/test_registry_conformance.py` (#169).
- `calibrax.metrics`: moved the array computation of `r_squared`
  (`coefficient_of_determination`), `pearson_correlation`, `concordance_correlation`,
  `explained_variance`, `skewness`, `autocorrelation`, `correlation_preservation`,
  `seismic_cross_correlation_misfit`, and the clustering internal metrics
  (`silhouette_score`, `calinski_harabasz_score`, `davies_bouldin_score`) under
  `@jax.jit(inline=True)` helpers (keeping input conversion, shape checks, empty-input
  handling, and masked/weighted `substitute_excluded` guards outside), eliminating eager
  Python-level JAX dispatch overhead while keeping the scale-, offset-, and
  constant-input-safe two-pass formulas intact and adding a single-dispatch eager cost
  regression test in `tests/metrics/test_eager_cost.py` (#175).
- `calibrax.metrics`: scaled norm-type metrics by `substrax.math.pow2_divisor` /
  `substrax.math.scaled_norm` and a shared max-magnitude `scaled_lp_norm` helper so float32
  values and gradients remain accurate across `1e-30..1e30` and high orders `p` without
  underflowing to `0` or overflowing to `inf` (`rmse`, `per_sample_h1_error`, `h1_error`,
  `euclidean_distance`, `minkowski_distance`, `mahalanobis_distance`, `randers_distance`,
  `spectral_distance`, `stiefel_distance`, `earth_movers_distance`, `wasserstein_1d`, and
  `sliced_wasserstein`), raised explicit empty-sample `ValueError`s in `earth_movers_distance`
  and `sliced_wasserstein`, reduced float32 summation cancellation in `energy_distance` via a
  shared `jax.lax.map`-tiled row-mean helper in `_pairwise.py`, documented that
  `chi_squared_divergence` requires discrete probability distributions summing to 1, and added
  registry-wide degree-1 scale-homogeneity conformance tests in
  `tests/metrics/test_registry_conformance.py` (#167).

### Breaking

- `calibrax.metrics.learning`: made `HardNegativeMiner.mine` and `SemiHardMiner.mine`
  JIT-, `vmap`-, `scan`-, and `nnx.jit`-compatible with fixed-shape `(n * n,)` outputs
  (one slot per `(anchor, positive)` pair in row-major order), registered `MinedIndices`
  as a JAX pytree and Flax NNX data type with an added boolean `valid` mask, shared the
  chunked `_pairwise_distances` helper (`substrax.math.pow2_divisor` with
  `substrax.math.safe_norm` over 64-row chunks via `substrax.control_flow.map_in_chunks`)
  across both miners (with stopped gradients and `working_float_dtype` promotion) and mined `TripletMarginLoss`, selected semi-hard
  negatives in `O(n^2 log n)` time and `O(n^2)` memory via stable per-anchor sort and
  `searchsorted(..., side="right")` while keeping non-finite pairs valid so corrupt
  embeddings surface as `NaN`, extended `TripletMarginLoss.__call__` to accept
  `mined=MinedIndices` via `working_float_dtype` promotion, index-gathered pairwise
  distances, and `self._reducer(..., mask=mined.valid)` (avoiding `O(n^2 * dim)` copies
  and narrow-dtype count overflow), and updated the metric learning guide and example (#181).
- `calibrax.metrics.functional.graph.resistance_distance`: replaced the Laplacian
  `jnp.linalg.pinv` implementation with star-mesh (Schur complement) elimination on
  pre-scaled non-negative edge conductances (Alfa, Xue & Ye 2002) followed by anchored
  direct resistance back-substitution via `substrax.control_flow.segmented_remat_scan`
  (bounding reverse-mode gradient memory to `O(n^(5/2))`), preserving accuracy on long
  paths (128+ nodes), cycles, weights across `1e-30..2e38`, and weakly connected clusters
  (both globally and intra-cluster), returning `jnp.inf` between disconnected components
  with finite gradients within components, preserving `float64` via `working_float_dtype`,
  returning `NaN` with zero gradient for non-finite or negative off-diagonal weights,
  raising `ValueError` for non-square inputs, and avoiding cuSOLVER `gesvdj` on CUDA (#168).
- `calibrax.metrics`: populated `"scale"` and `"translation"` entries in
  `MetricProperties.invariances` across built-in registrations, added registry-wide
  float32 scale (`1e-30..1e30`) and translation (`1e2..1e6`) conformance and completeness
  checks in `tests/metrics/test_registry_conformance.py`, and fixed every scale-, offset-,
  gradient-, and zero-target defect detected (#164):
  - `silhouette_score`, `calinski_harabasz_score`, and `davies_bouldin_score`: scale
    features by a shared `substrax.math.pow2_divisor` and two-pass centre per column via
    `_scaled_centered(..., zero_constant=True)` so scores and gradients stay accurate
    across `1e-30..1e30` and offsets `1e2..1e6` and constant features (`0.1`, `0.9`)
    return their documented degenerate values, preserve `float64` under
    `jax.enable_x64(True)`, test exact zero with `== 0`, and return `NaN` if any feature
    is non-finite.
  - `manifold_radii`, `manifold_precision`, `manifold_recall`,
    `density_weighted_precision`, and `density_weighted_recall`: scale point clouds by a
    shared `substrax.math.pow2_divisor` (scaling `manifold_radii` back by the divisor),
    replace `jnp.sqrt` with `substrax.math.safe_root` in `_nearest_neighbors` so
    `jax.grad` of density-weighted precision and recall is finite and matches float64
    central differences instead of `NaN` (updating `density_weighted_precision`'s registry
    metadata to `is_differentiable=True`), preserve `float64` under
    `jax.enable_x64(True)`, and return `NaN` if any input feature is non-finite.
  - `skewness`: uses `_scaled_centered` two-pass centring followed by power-of-two
    residual rescaling so large offsets (`1e2..1e6`) stay accurate and constant samples
    (including values whose float32 mean rounds, such as `0.1` and `0.9`) return `NaN`
    with exact zero gradient (previously `0.0` or `1.0`).
  - `seismic_relative_model_misfit` and `seismic_l2_misfit_normalized`: delegate to
    `relative_error` and `relative_l2_norm_ratio ** 2`, returning `NaN` with exact zero
    gradient when `targets` is all zeros (previously `0.0`).
  - `spd_log_euclidean_distance` and `spd_affine_invariant_distance`: scale each matrix
    independently by `substrax.math.pow2_divisor` and restore `(log scale_a - log scale_b) I`
    (or `(log scale_b - log scale_a) I`), avoiding absolute `eps` clamping across
    asymmetric factor pairs `(1e-9, 1)`, `(1, 1e9)`, and `(1e-30, 1e30)` with finite
    gradients.
  - `per_sample_relative_h1` and `relative_h1_error`: delegate uniform weights to
    `relative_l2_norm_ratio` on the concatenated field and gradient vector and keep explicit
    quadrature weights (including signed rules with negative weights) inside
    `pow2_divisor`-rescaled quadratic sums so `1e-30..1e30` scales stay accurate, tiny
    targets (`1e-25`) do not underflow to `0.0`, and zero or non-positive target integrals
    return `NaN` with exact zero gradient (matching `per_sample_relative_l2`).
  - `frechet_feature_distance`: subtract `mean(real)` from both matrices before two-pass
    mean/QR computation so offsets up to `1e6` preserve both value and gradient accuracy.
  - `relative_absolute_error` and `macro_relative_absolute_error`: apply a second
    centring pass in `_masked_rae` so offsets up to `1e6` preserve both value and gradient
    accuracy.
  - `rmsd`: centre `a - b` in two passes instead of centring each conformation separately,
    removing offset cancellation up to `1e6` for common and independent shifts.
  - `excess_aurc`: subtract `min(errors)` before evaluating empirical and oracle AURC so
    shifted error arrays do not cancel.
  - `spread_skill_ratio`: subtract `target` from `predictions` and divide by
    `substrax.math.pow2_divisor` before computing variance and squared error, keeping both
    `1e-30..1e30` scales and `1e6` offsets accurate across unweighted, masked, and weighted
    paths.
  - `sliced_wasserstein`: draw projection directions in `float32` before casting to the
    working dtype and subtract the symmetric midpoint origin before projection so float32
    and float64 share directions and offsets up to `1e6` cancel cleanly.
- `calibrax.metrics`: made scale- and offset-invariant statistics independent of data units
  across `1e-30..1e30`, overflowing means, large offsets (`1e2..1e6`), outliers, and tiny
  weights (`1e-9`) via a shared single-min/max-pass power-of-two scaling and corrected
  two-pass centering helper (Chan, Golub & LeVeque 1983) in `metrics/_utils.py` (`weighted_mean`,
  `coefficient_of_determination`, `r_squared`, `r_squared_adjusted`, `explained_variance`,
  `pearson_correlation`, `_weighted_pearson`, `_pearson_correlation_matrix`,
  `concordance_correlation`, `kendall_tau`, weighted `spearman_rank_correlation`,
  `autocorrelation`, `cosine_distance` via cancellation-free `0.5 * ||x_hat - y_hat||_2^2`,
  `signal_to_noise_ratio`, `seismic_cross_correlation_misfit`, `seismic_velocity_ssim_misfit`,
  `_density_weighted_coverage`, `vendi_score`, `_registrations/calculate.py` delegating
  `relative_error` and `explained_variance`, and shared `normalize_l2` across
  `learning/{angular,contrastive,proxy}.py` and `plugins/{text,image}.py`). Constant inputs
  now return `NaN` with exact zero gradient for correlation, `r_squared`, `r_squared_adjusted`,
  and `explained_variance` (including through `calculate_all`), differing deliberately from
  `scikit-learn`'s `0`/`1` defaults; `concordance_correlation` returns `0.0` when one input is
  constant or both are different constants and `NaN` when both are the same constant;
  `cosine_distance` returns `NaN` with exact zero gradient for a zero vector (previously `1.0`);
  `signal_to_noise_ratio` returns `+inf` for zero noise, `-inf` for zero signal, and `NaN` for
  both or non-finite inputs; `seismic_velocity_ssim_misfit` against a constant target falls back
  to the scaled unit range instead of `_EPSILON` (changing non-identical constant-target misfit
  from `1.0` to `0.41`); `NaN` inputs propagate everywhere, and infinities give `NaN` except in
  rank statistics (`kendall_tau`, `spearman_rank_correlation`), where infinities are ordered, and
  `r_squared` with an infinite prediction (which returns `-inf` because the residual is infinite)
  (#159).
- `calibrax.metrics.functional.regression.{relative_error,per_sample_relative_l2,relative_l2_error}`:
  unified with `spectral_convergence` on the shared `relative_l2_norm_ratio` helper built on
  `substrax.math.scaled_norm_ratio` over halved differences, so near-`finfo.max` inputs and wide
  scale separations (`2^121`, `2^-120`) stay finite and match float64 references, tiny targets
  (e.g., `1e-20`, `1e-25`) no longer underflow to `0.0` or saturate on `_EPSILON`, `relative_error`
  now returns `float32` for `bfloat16` inputs (matching `per_sample_relative_l2` and
  `relative_l2_error`), zero targets return `NaN` with finite zero gradient, and masked-out /
  zero-weighted `NaN` samples in `relative_l2_error` are excluded while active zero-target samples
  propagate `NaN` (#157).
- `calibrax.metrics.functional.audio.spectral_convergence`: replaced the whole-signal complex
  `rfft` + `_EPSILON` formula with the published STFT magnitude-spectrogram Frobenius-norm ratio
  `|| |STFT(targets)| - |STFT(predictions)| ||_F / || |STFT(targets)| ||_F` (Arik et al. 2018,
  arXiv:1808.06719, Eq. 1) via `jax.scipy.signal.stft(..., boundary="even", padded=False)`
  matching `auraloss` (`n_fft=1024`, `hop_length=256`, `window="hann"`) and `ParallelWaveGAN`
  reflect-padded `torch.stft` framing, sharing the `substrax.math.scaled_norm_ratio` helper,
  returning `NaN` on silent references (deliberately differing from `auraloss`/`ParallelWaveGAN`
  clamping), propagating `NaN` across batched `jnp.mean` (use `jax.vmap` for per-signal values),
  raising `ValueError` for `length < n_fft` or invalid STFT parameters, and updating the registry
  entry to `is_symmetric=False` (#154).
- `calibrax.metrics.functional.generative.dcr_share`: now raises `ValueError` naming both sample
  counts when `train.shape[0] != holdout.shape[0]`, enforcing the equal-size split precondition
  required for the calibrated `0.5` baseline (#154).
- `calibrax.metrics.plugins.image.FIDMetric` and `InceptionScoreMetric`: require the InceptionV3
  feature extractor to be configured at construction (`load_backbone=True` or
  `feature_extractor=...`), removing implicit first-use backbone loading from `_extract_features`
  so all three image plugin metrics follow one fixed-structure policy (#156).
- `calibrax.metrics.plugins.image.LPIPSMetric`: require the feature extractor to be configured at
  construction (`load_backbone=True` or `feature_extractor=...`) so module structure stays fixed
  after initialization and behaves identically eagerly and under `jax.jit`/`nnx.jit`. Removed
  implicit backbone loading in `compute_from_images`, the `Tracer`-only refusal branch, and the
  post-construction `load_backbone()` method; calling `compute_from_images` without an extractor
  now raises the same `RuntimeError` in eager and traced execution (#156).

### Changed

- `.github/workflows/`: replaced the duplicated build and unlocked fresh-wheel jobs in
  `publish.yml` and `upstream-compat.yml` with calls to
  `avitai/substrax/.github/workflows/python-gates.yml@da9b24fcd5c1c1b2b703204eb8c161701b1af549`
  (`only-build: true`, importing `calibrax`, `calibrax.core.adapters`, and `flax.nnx`), added
  `check-release` in `publish.yml` using
  `avitai/substrax/.github/actions/check-release@da9b24fcd5c1c1b2b703204eb8c161701b1af549` so
  releases verify the built distribution version against the tag and publish the gate's
  `python-package-distributions` artifact without a second build, and pinned `version: "0.13.4"`
  on every `astral-sh/setup-uv` workflow step (avoiding `uv 0.14.0` wheel retention under
  `astral-sh/uv#24194`).
- Dependencies: raised `substrax` floor from `>=0.1.55,<0.1.56` to `>=0.1.56,<0.1.57` (including
  `substrax[modal]` and `substrax[notebooks,testing]` extras) and relocked `uv.lock` to adopt
  `substrax.math.scaled_norm_ratio`.

## [0.1.42] - 2026-12-27

### Added

- `calibrax.metrics.functional.generative`: added `closest_record_distances` (2D-tiled
  record-level Gower / SDMetrics distance in `[0, 1]` supporting mixed numerical and
  categorical columns via `categorical` and SDMetrics missing-value rules, scaled from
  `reference` only via non-missing ranges) and `dcr_share`
  (holdout DCR share `mean(d_train < d_holdout) + mean(d_train == d_holdout) / 2` using
  training column ranges, registered in `MetricRegistry` under `"generative"`) (#151).

### Changed

- Dependencies: capped `jax>=0.12.1,<0.12.2`, `jaxlib>=0.12.1,<0.12.2`, and
  `jax[cuda12]>=0.12.1,<0.12.2` until a `flax` release ships commit `b3243f77` for
  `google/flax#5709` (tracked in `avitai/substrax#186`), and added the unlocked
  `verify-fresh-install` wheel-import gate to `.github/workflows/publish.yml`.

### Breaking

- `calibrax.metrics.functional.statistical.correlation_preservation`: now scores each defined
  off-diagonal feature pair as `1 - |r_real - r_gen| / 2` in `[0, 1]` without clipping or
  `nan_to_num`, detects constant columns by exact equality (`max == min`), returns `NaN`
  when fewer than two features or samples exist or no pair is defined (instead of `1.0` or
  treating undefined correlations as `0.0`), and preserves `float64` via
  `working_float_dtype` (#151).
- `calibrax.metrics.functional.generative`: `_prepare_feature_arrays` now preserves `float64`
  via `_promote_working_float` and raises `ValueError` for zero columns or zero samples;
  `distance_to_closest_record` and `memorization_rate` now use the 2D-tiled record-level
  search with optional `categorical` column mask and `chunk_size` (with `memorization_rate`
  deciding exact equality per column alongside the distance pass to avoid float underflow),
  putting `distance_to_closest_record` on `[0, 1]` independently of column count (#151).

## [0.1.41] - 2026-12-26

### Added

- `calibrax.metrics.plugins.vision_backbones`: added pretrained Flax NNX vision feature
  extractors `AlexNetFeatures` (`relu1`..`relu5`), `VGG16Features` (`relu1_2`..`relu5_3`),
  `SqueezeNetFeatures` (`slice1`..`slice7`, with exact `ceil_mode=True` max pooling),
  `InceptionV3Features` (TensorFlow 2015-12-05 `fid_inception_v3` with 2048-D `pool3`
  features, 1008-class logits/probabilities, `count_include_pad=False` average pooling in
  `Mixed_5b..7b`, max pooling in `Mixed_7c`, and `antialias=False` bilinear resizing matching
  `pytorch-fid` rather than `clean-fid` antialiased resizing, Parmar et al., CVPR 2022), and `load_lpips_backbone`, backed by `pooch`
  SHA-256-verified cached weight loading (`calibrax[vision]` extra) and zero-pickle
  `.safetensors`, PyTorch ZIP, and PyTorch legacy non-ZIP parsers (#145).

### Changed

- `calibrax.metrics.plugins.image`: wired end-to-end raw RGB image evaluation into
  `LPIPSMetric` (`compute_from_images`, `load_backbone`, and `update(images_a=..., images_b=...)`),
  `FIDMetric` (replacing the raw-image flattening fallback with `InceptionV3Features` `pool3`
  extraction), and `InceptionScoreMetric` (`update(images=...)` via `InceptionV3Features`
  class probabilities) (#145).
- Dependencies: raised `substrax` floor to `>=0.1.55,<0.1.56` across core, `dev`, and `test`
  dependency tables and relocked `uv.lock`.
- `calibrax.metrics.functional._crps`: replaced inline `@jax.checkpoint` + `jax.lax.map` in
  `_per_sample_crps_scaled_jvp` with `substrax.control_flow.map_in_chunks`.

### Breaking

- `calibrax.metrics.functional`, `calibrax.profiling.timing`, and `calibrax.statistics`:
  switched remaining user-supplied integer count checks (`unbalanced_sinkhorn_plan` /
  `unbalanced_sinkhorn_divergence` `max_iter`, `seismic_unbalanced_ot_misfit` `max_iterations`,
  `exceedance_calibration` `num_bins`, `inception_score_per_split` `splits`, `autocorrelation`
  `max_lag`, `TimingCollector` `warmup_iterations` / `num_batches`, `time_calls` `iterations` /
  `warmup`, `compare_calls` `rounds` / `calls_per_arm` / `warmup`, `hoeffding_bentkus_upper_bound` `n`, `wsr_upper_bound` `grid_size`,
  `calibration_e_process` `lag`, and `diebold_mariano_test` `horizon`) onto
  `substrax.validation.validate_positive_int` and `validate_non_negative_int`. Booleans, floats,
  and non-integer values now raise `TypeError` instead of `ValueError` or silently succeeding,
  and PEP 357 `__index__` integers (such as `numpy.int64`) are accepted and normalized to `int`.
- `calibrax.metrics.functional`: switched `energy_distance` (`chunk_size`), `energy_score`
  (`member_chunk_size`), and `variogram_score` (`feature_chunk_size`) optional chunk-size
  validation onto `substrax.validation.validate_positive_int`. Booleans, floats, non-scalar
  arrays, and JAX tracers now raise `TypeError` instead of `ValueError`, and PEP 357 `__index__`
  integers (including `numpy` and concrete 0-D `jax` integers) are accepted and normalized to
  `int`.
- `calibrax.statistics.bootstrap`: switched `batch_size`, `num_resamples`, and `block_length`
  validation onto `substrax.control_flow.check_batch_size` and
  `substrax.validation.validate_positive_int`. Booleans, floats, non-scalar arrays, and JAX
  tracers now raise `TypeError` (previously `block_length=True` raised `ValueError` and
  `batch_size=True` was accepted), PEP 357 `__index__` integers (including `numpy` and concrete
  0-D `jax` integers) are accepted and normalized to `int`, and values `< 1` raise `ValueError`
  with the shared `must be a positive integer >= 1` message.

## [0.1.40] - 2026-12-24

### Added

- `calibrax.core`: added `validate_scalar_bound` alongside `eager_scalar_float` and
  `validate_scalar_numeric`, enforcing scalar finite/range bounds on concrete values and eager
  `jax.grad` / `jax.jvp` tracers via a `TracerBoolConversionError` fallback while letting
  `jax.jit` and `jax.vmap` trace cleanly; migrated Calibrax's Sinkhorn, unbalanced Sinkhorn,
  ranking, survival, rank-fraction, and significance scalar validators onto it.

### Changed

- `calibrax.metrics.plugins.image`: implemented the Zhang et al. (CVPR 2018, Eq. 1)
  reference LPIPS formula on `LPIPSMetric` with channel-wise unit L2 normalization
  (`x / (safe_norm(x) + 1e-10)`) computed in at least `float32` so `float16` zero
  maps remain finite, bias-free non-negative per-channel linear weights, spatial
  mean, and layer sum; replaced the host list accumulator with `nnx.metrics.Average`
  for `nnx.jit(update)` compatibility (empty `compute()` now returns `nan`);
  bundled converted v0.1 calibration weights for the `alex`, `vgg`, and `squeeze`
  backbones from `lpips` 0.1.4 (BSD-2-Clause) with `scale_lpips_images`,
  `LPIPS_BACKBONE_CHANNELS`, `load_weights`, `clamp_weights`, and pure-JAX
  `compute_per_sample` returning `(batch,)` with zero host syncs; evaluating an
  uncalibrated metric outside fitting mode (`train()`) now raises `RuntimeError`.
- `calibrax.metrics`: raised `substrax` floor to `>=0.1.54,<0.1.55`, deleted the duplicate
  private `calibrax.metrics._spd` module, and switched `frechet_distance`,
  `spd_affine_invariant_distance`, and `spd_log_euclidean_distance` onto
  `substrax.math.{matrix_sqrtm,matrix_inv_sqrtm,matrix_log_spd}`.
- `calibrax.metrics.functional.seismic`: replaced `jnp.frexp` in `_pow2_exponent` with
  subnormal-exact `substrax.math.frexp` (no `jnp.frexp` remains in `src/calibrax`).
- `calibrax.statistics.ranks`: Breaking: deleted `_validate_positive_int` and
  switched `conformal_quantile_rank`, `conformal_plus_ranks`, `screening_cutoff_count`,
  `farey_floor_rational`, and `discrete_bh_count_thresholds` onto
  `substrax.validation.validate_positive_int`. Concrete 0-D integer JAX scalars and other
  PEP 357 `__index__` objects are now accepted (previously rejected with `TypeError`),
  booleans, floats, non-scalar arrays, and JAX tracers raise `TypeError`, and values `< 1`
  raise `ValueError` with the shared `must be a positive integer >= 1` message.

### Fixed

- `calibrax.metrics.functional.seismic.seismic_wasserstein2_misfit`: evaluated exact-knot
  quantile fractions through `1 + (num - den) / den` when `num == den`, eliminating the CUDA
  non-correctly-rounded `float32` division residue (`~3.8e-17` measured on RTX 4090) so identical
  inputs yield an exact `0.0` gradient on GPU as well as CPU while preserving exact off-identity
  derivatives (#139).

## [0.1.39] - 2026-12-22

### Added

- `calibrax.metrics.functional.divergence`: added vectorized `energy_distance` V-statistic
  (`1D`/`2D`/`3D`, `0 < beta <= 2`, optional tiled `chunk_size` sharing `_pairwise.py` with
  `energy_score`, radix-2 rescaling, and registered Tier 0 entry bringing the registry to
  177 metrics across 22 domains); expanded `kl_divergence`, `reverse_kl_divergence`,
  `js_divergence`, and `wasserstein_1d` with `axis`, `reduction`, `weights`,
  `log_p`/`log_q`/`eps`, and `order >= 1.0` with exact unequal-size quantile integration
  and zero-at-tie gradients across all orders.

### Changed

- `pyproject.toml`: enabled `xfail_strict = true`, configured `JAX_NUM_CPU_DEVICES=8` by
  default in `[tool.pytest_env]`, and removed stale `scipy.stats` `importorskip` guards.
- `calibrax.metrics.functional.manifold`: `spd_affine_invariant_distance` and
  `spd_log_euclidean_distance` now compute in the inputs' working floating dtype instead
  of casting unconditionally to `float32`.
- `calibrax.metrics.functional.divergence`: delegated default KL/JS elementwise terms to
  `jax.scipy.special.rel_entr` — `q = 0` with `p > 0` now returns `+inf` (instead of a
  finite/negative value), terms with `p <= 1e-8` are no longer dropped, negative
  probabilities return `+inf` consistently across probability and log-input paths, and
  `eps`-clipped probabilities are renormalized along the distribution axis so KL stays in
  `[0, inf)`. Corrected `MetricProperties.is_true_metric` to `False` for `js_divergence`
  and `energy_distance` (their square roots satisfy the triangle inequality).
- `calibrax.metrics` and `calibrax.statistics`: negative numeric mask entries now evaluate
  to `False` via `substrax.math.as_bool_mask`. Under `jax.enable_x64(True)`, `roc_auc`,
  `average_precision`, `sinkhorn_plan`, `sinkhorn_divergence`, and
  `unbalanced_sinkhorn_plan` now follow the `working_float_dtype` policy (upcasting
  `bfloat16`/`float16`/`int`/`bool` to `float32` and preserving `float64`).
- Updated sibling dependency pin to `substrax>=0.1.53,<0.1.54`, retired the duplicate
  order-2 `safe_root` eager-dispatch test now owned by `substrax`, and upgraded transitive
  `sqlparse` to `0.6.1` (`CVE-2026-112307`).

### Fixed

- `calibrax.metrics._spd`: added arbitrary-order `jax.lax.custom_linear_solve`
  Daleckii-Krein / Lyapunov `custom_jvp` rules composed with Kato's differentiable Riesz
  spectral projector ``P_+(A)`` (``P f(M) P + f(eps) Q`` with well-conditioned
  ``M = P A P + alpha Q`` and a three-region logarithm kernel for wide eigenvalue ratios)
  to `matrix_sqrtm`, `matrix_inv_sqrtm`, and `matrix_log_spd`, supporting batched
  `(..., d, d)` inputs, single-`eigh` compiled graphs, exact first-, second-, and
  higher-order AD away from the ``lambda == eps`` kink (including repeated active,
  repeated floored, and mixed active/floored covariances in `spd_affine_invariant_distance`,
  `spd_log_euclidean_distance`, and `frechet_distance`), and float32 conditioning
  independent of `eps`.
- `calibrax.metrics` and `calibrax.statistics`: replaced raw boolean mask casts with
  `substrax.math.as_bool_mask` (including `r_squared_adjusted`, `false_discovery_proportion`,
  and `empirical_power`) so `NaN` mask entries evaluate to `False`; hardened `weighted_mean`,
  `coefficient_of_determination`, `pearson_correlation`, `kendall_tau`, `classwise_ece`,
  `ndcg`, `roc_auc`, and `average_precision` for `jax.numpy_dtype_promotion("strict")`
  across `{float32, bfloat16, float16, int32, bool}` with `x64` off and on; moved
  `noninferiority.py` Holm-Bonferroni adjustment to `float64` via the shared
  `calibrax.statistics.significance.holm_bonferroni_adjust` kernel.
- `calibrax.metrics.functional.seismic`: rescaled `seismic_awi_misfit` traces, lags, and
  matching filters by exact powers of two and added a `custom_jvp` rule with `jnp.ldexp`
  scale-back for the unnormalized branch, keeping values and both gradients accurate across
  extreme `float32` amplitude ratios (`1e-20` to `1e20`) and sample spacings (`1e-3` to
  `1e3`) down to float32's normal-number limit; clarified circulant FFT Tikhonov solve and
  inactive-trace mean semantics in the docstring.

## [0.1.38] - 2026-12-22

### Changed

- Updated sibling dependency pin to `substrax>=0.1.51,<0.1.52` and delegated
  `calibrax.metrics._utils._promote_working_float` and mask conversion in
  `sample_keep_mask` / `excluded_difference` to `substrax.math.working_float_dtype`
  and `substrax.math.as_bool_mask`.

### Fixed

- `calibrax.metrics._utils`: typed zero constants in `substitute_excluded`, `sample_keep_mask`,
  and `excluded_difference` so masked exclusion works cleanly across `bfloat16`, `float16`,
  `float32`, and `float64` under `jax.numpy_dtype_promotion("strict")` and
  `jax.numpy_rank_promotion("raise")`.
- `calibrax.metrics.functional.geometric`: `chamfer_distance`, `directed_hausdorff`,
  `hausdorff_distance`, `rmsd`, `pairwise_rmsd`, and `earth_movers_distance` (`p != 2`) now
  preserve `float64` precision under `jax.enable_x64(True)`, avoid overflow/underflow via
  `substrax.math.scaled_norm`, hit exact `0.0` with finite zero gradients on identical sets,
  and sanitize masked non-finite coordinates before dtype casts so eager and jitted AD stay
  clean under `jax.debug_nans(True)` and `jax.debug_infs(True)`.

## [0.1.37] - 2026-12-21

### Changed

- Updated sibling dependency pin to `substrax>=0.1.50,<0.1.51` and upgraded locked `docutils`
  `0.22.4 -> 0.23.1` (`CVE-2026-144963`, `CVE-2026-144966`).

### Fixed

- `calibrax.metrics.functional.seismic` and `calibrax.metrics.functional.image.ssim`: preserve
  `float64` precision (under `jax.enable_x64(True)` and `jax.numpy_dtype_promotion("strict")`)
  across `seismic_l2_misfit`, `seismic_l2_misfit_normalized`, `seismic_relative_model_misfit`,
  `seismic_cross_correlation_misfit`, `seismic_velocity_ssim_misfit`,
  `seismic_wasserstein2_misfit`, `seismic_soft_dtw_misfit`, and `ssim` instead of downcasting
  to `float32`.

## [0.1.36] - 2026-12-21

### Added

- `calibrax.statistics.bootstrap_p_value_from_interval` and optional BCa parameter fields
  (`bias_correction`, `acceleration`, `bca_valid`) on `BootstrapInterval`: reuse a single
  bootstrap and leave-one-out jackknife pass across confidence intervals and multiple
  one-sided/two-sided p-value evaluations under `jax.jit`, `jax.debug_nans`, and strict dtype
  promotion.
- `calibrax.metrics.functional.divergence`: added log-domain `unbalanced_sinkhorn_plan` (with
  implicit Schur-complement JVP) and debiased `unbalanced_sinkhorn_divergence` (with KL marginal
  relaxation and dual envelope-theorem AD), re-exported from `calibrax.metrics.functional` and
  registered as `unbalanced_sinkhorn_divergence`.
- `calibrax.metrics.functional.seismic`: added `seismic_envelope_misfit` (FFT Hilbert
  instantaneous-envelope L2), `seismic_awi_misfit` (Adaptive Waveform Inversion regularized
  Wiener matching filter), and `seismic_unbalanced_ot_misfit` (entropic unbalanced Sinkhorn
  divergence on 1-D quadratic time cost), registered in the `seismic` domain and re-exported from
  `calibrax.metrics.functional`.

### Changed

- Updated sibling dependency pin to `substrax>=0.1.49,<0.1.50`.
- `.github/workflows/security.yml`: run venv-free `audit-lock@c085aa3ba397` and single-pass `bandit -ll` via `uvx` on `ubuntu-slim` with `uv 0.13.4`.
- `.github/workflows/build-verification.yml`, `.github/workflows/upstream-compat.yml`,
  `pyproject.toml`: constrain PR wheel verification to exported `uv.lock` constraints (`-c`),
  move unpinned fresh-PyPI and latest-JAX-stack checks to a weekly non-blocking
  `upstream-compat.yml` (`--exclude-newer false`), and configure a 7-day external
  `[tool.uv] exclude-newer` cooldown (exempting `calibrax` and `substrax`) with
  `required-version = ">=0.13.4"`.

## [0.1.35] - 2026-12-20

### Added

- `calibrax.statistics.bootstrap_p_value`: pure-JAX, `jax.jit`-compatible bootstrap p-value
  inverting percentile or Efron's bias-corrected and accelerated (BCa) confidence intervals
  (`alternative` in `{"two-sided", "greater", "less"}`), accepting scalar or array
  `null_value` thresholds in a single bootstrap/jackknife pass.
- `calibrax.metrics.kernels`: `GaussianKernel`, `LaplaceKernel` and `PolynomialKernel`, frozen
  dataclasses registered as JAX pytrees and as Flax NNX data. Hyperparameters are leaves, so one
  compiled function serves every bandwidth, a vmap can run over bandwidths, and a module may hold
  a kernel; the polynomial degree is static. `PolynomialKernel` defaults to scikit-learn's and
  KID's degree 3, `gamma = 1 / d`, `coef = 1`; degree 1, gamma 1 and coef 0 is the linear kernel.
- `calibrax.metrics.functional.geometric.earth_movers_distance`: the exact `W_p` between
  equal-size point sets, registered in the `geometric` domain. scipy's `linear_sum_assignment`
  solves the matching on the host from float64 costs through one `jax.pure_callback` per call,
  batched under `vmap`; its inputs pass through `stop_gradient`, so the device recomputes the
  matched cost and differentiates it in forward and reverse mode (Danskin's theorem). A
  non-finite point gives `NaN`. The callback needs a CPU device in `JAX_PLATFORMS`.
- `calibrax.metrics.stateful`: JAX-native weighted streaming sufficient statistics (Pebay 2016)
  with exact pairwise and tree reductions for sharded evaluation: `MomentsState`,
  `CovarianceState`, `moments_from_batch`, `covariance_from_batch`, `merge_moments`,
  `merge_covariance`, `tree_merge_moments`, `tree_merge_covariance`, `moments_summary`,
  `covariance_summary`, `StreamingMoments`, `StreamingCovariance`, and `MeanAccumulator`.
- `calibrax.metrics.functional.forecasting` (re-exported from `calibrax.metrics.functional` and
  registered in the metric registry): `almost_fair_crps` (Lang et al. 2024),
  `threshold_weighted_crps` (Allen, Ziegel & Ginsbourger 2024), and `exchangeable_ensemble_pit`
  (Czado, Gneiting & Held 2009).
- `calibrax.statistics.sequential` (re-exported from `calibrax.statistics`):
  `hoeffding_bentkus_upper_bound` (Bates et al. 2021), one-sided `wsr_upper_bound`
  (Waudby-Smith & Ramdas 2024; Bates et al. 2021), and lag-h `calibration_e_process` /
  `CalibrationEProcessResult` (Arnold, Henzi & Ziegel 2023).

### Changed

- `mmd` and `mmd_squared_unbiased` take a required `kernel=` kernel object and optional
  per-sample weights `a` and `b`, each scaled to sum 1; the `kernel` string and `bandwidth`
  arguments are removed. A 0/1 mask as weights gives the statistic of the kept samples at a
  fixed shape. The unbiased estimate divides each within-sample sum by
  `sum_{i != j} a_i a_j`, which is unbiased for weights fixed before sampling. Inputs keep
  their floating dtype (float64 stays float64, half precision is promoted to float32) where they
  were cast to float32 before. The registry's `mmd` and `mmd_squared_unbiased` entries use
  `MMD_REGISTRY_KERNEL`, a Gaussian kernel of bandwidth 1.0, and return the values they returned
  before.
- `calibrax.metrics.functional._crps` (`crps`, `fair_crps`, `almost_fair_crps`,
  `threshold_weighted_crps`): upgraded the shared ensemble CRPS kernel to the factored
  adjacent-gap spacing identity with a rematerialized, sample-chunked `O(N * M log M)`
  `searchsorted` midrank custom JVP — eliminating large-offset catastrophic cancellation,
  preserving exact tie symmetry and zero spread on constant ensembles, and bounding reverse-mode
  HLO temporary memory to `O(min(N, 256) * M)`.
- `calibrax.metrics.functional.forecasting`: added optional `member_chunk_size` tiling to
  `energy_score` and `feature_chunk_size` tiling to `variogram_score` for bounded-memory
  evaluation on large ensembles and high-dimensional targets, plus derivative-only near-tie
  regularization (`hypot(|diff|, eps)`) for smooth fractional powers without altering primal
  values.
- Updated sibling dependency pin to `substrax>=0.1.47,<0.1.48` and raised the `jax`/`jaxlib`
  floor to `>=0.12.1`.
- **Breaking:** `sliced_wasserstein`, `bootstrap_interval`, and `BootstrapMetric.compute` now
  require an explicit single JAX PRNG key (`key: jax.Array`) validated via
  `substrax.rng.require_key` instead of polymorphic `nnx.Rngs` objects.
- `calibrax.metrics._utils.safe_log` now delegates to `substrax.math.safe_log`.

### Fixed

- Replaced eager `jnp.nan` construction in conditional masking paths across metrics and
  statistics with `substrax.solver.nan_when_false`, so valid inputs run cleanly under
  `jax.debug_nans(True)`.
- Unified `bootstrap_interval` quantile interpolation on `_percentile_traced` with explicit
  working-dtype resolution so `int32` and `float64` statistics trace cleanly under
  `jax.numpy_dtype_promotion("strict")`.

## [0.1.34] - 2026-12-19

### Added

- `calibrax.statistics.ranks`: `midranks` (re-exported from `calibrax.statistics`) providing
  a single JAX-native, `jit`/`vmap`-compatible implementation of 1-based tie-invariant
  average mid-ranks (matching `scipy.stats.rankdata(..., method="average")` for unit weights
  and R's `Hmisc::wtd.rank` for frequency weights) with explicit `mask`, `weights`, and
  `nan_policy` (`"propagate"` or `"omit"`), shared directly by
  `calibrax.metrics.functional.statistical.spearman_rank_correlation`.

### Changed

- Updated sibling dependency pin to `substrax>=0.1.46,<0.1.47` and moved the locked
  `jax`/`jaxlib` pair from `0.11.1` to `0.12.1` (with `flax` `0.12.12`).

### Fixed

- The shared metric helpers annotate `dtype` as `jax.typing.DTypeLike`, the type that covers
  `jnp.float32`, so calibrax type-checks against jax 0.12 as well as 0.11.
- `ssim`, `ms_ssim` and `seismic_velocity_ssim_misfit` compute the local variances and the
  covariance from each image shifted by its mean (Chan, Golub and LeVeque, 1983). The float32
  values and gradients were wrong when an image's mean was large compared with its spread: noise
  on an offset of 1000 scored -12 where SSIM is 0.02. Scores of `[0, 1]` images move by about
  1e-6 or less.

## [0.1.33] - 2026-12-14

### Added

- `calibrax.metrics.functional.survival`: `interval_censored_coverage_bounds` (re-exported
  from `calibrax.metrics.functional`) computing sharp two-sided partial-identification
  coverage bounds under exact, left-, right-, and interval-censored observations with
  optional inclusion masks.

## [0.1.32] - 2026-12-14

### Added

- `calibrax.metrics.functional.regression`: `relative_absolute_error` (also added to the
  fused single-pass regression suite), `macro_relative_absolute_error`, `average_fold_error`,
  `geometric_mean_fold_error` (GMFE / AAFE), and `within_fold_fraction` (all registered under
  the `general` domain).
- `calibrax.metrics.functional.classification`: `delta_auprc` (prevalence-adjusted
  `average_precision - base_rate`, registered under `classification`).
- `calibrax.metrics.functional.uncertainty`: tie-invariant `risk_coverage_curve`,
  `area_under_risk_coverage` (AURC), `excess_aurc` (E-AURC), and censored
  `interval_violation_rate` (scalar metrics registered under `uncertainty`).
- `calibrax.metrics.functional.calibration`: `exceedance_calibration` (censored exceedance
  probability ECE over resolvable interval bounds, registered under `calibration`).
- `calibrax.statistics.repeatability` (`MIN_EVALUATION_SAMPLES`, `RepeatabilitySummary`,
  `estimate_repeatability_floor`) and `calibrax.statistics.ladder` (`LadderComparisonReport`,
  `evaluate_baseline_ladder`), re-exported from `calibrax.statistics`.
- `calibrax.analysis.pareto_nondominated_indices` (re-exported from `calibrax.analysis`):
  general ``M``-objective non-dominated index selection supporting arbitrary mixed
  optimization directions (``higher_is_better``), exact-tie preservation, and fail-fast
  validation rejecting non-finite (``NaN``/``Inf``) objective values.

### Fixed

- Exclude points with non-finite (``NaN``/``Inf``) metric values in
  `calibrax.analysis.pareto_front` instead of letting them leak onto the Pareto front as
  undominated points, and delegate 2-metric dominance to `pareto_nondominated_indices`.

### Breaking

- Removed `conformal_fdr_selection` from `calibrax.metrics.functional.calibration` and
  `calibrax.metrics.functional` (non-scalar selective-conformal procedure relocated to
  `opifex.uncertainty.conformal.selection`; scalar `false_discovery_proportion`,
  `empirical_power`, and `calibrax.statistics.ranks` primitives remain in `calibrax`).

## [0.1.31] - 2026-12-14

### Added

- `calibrax.statistics.f_survival` (re-exported from `calibrax.statistics`): pure-JAX,
  differentiable F-distribution survival function via `jax.scipy.special.betainc` supporting
  optional `loc` and `scale`, `float32`/`float64` precision preservation, `jax.jit`/`jax.vmap`,
  and double-`where` boundary gradient hygiene.
- `calibrax.statistics.benjamini_yekutieli_adjust` (re-exported from `calibrax.statistics`):
  step-up Benjamini-Yekutieli (2001) FDR adjustment under arbitrary dependence, sharing the
  step-up kernel with `benjamini_hochberg_adjust`.
- `calibrax.statistics.target_decoy_qvalues` (re-exported from `calibrax.statistics`):
  pure-JAX empirical target-decoy step-up q-values with conservative full-group tie handling,
  optional `pi0` scaling, and `pseudo_count` support (including Barber-Candes knockoff+
  with `pseudo_count=1.0`).

## [0.1.30] - 2026-12-09

### Added

- `calibrax.metrics.functional.sinkhorn_plan` and `SinkhornResult` (re-exported from
  `calibrax.metrics.functional.divergence`): log-domain Sinkhorn-Knopp entropic optimal transport
  coupling solver (Cuturi 2013; Peyre & Cuturi 2019) preconditioned by active row and column
  minima, checking bounded-chunk coupling L1 row-marginal convergence against mass-relative
  `threshold * sum(target_a)` (defaulting when `threshold=None` to
  `max(1e-6, (2 * (n + m) + 30) * u)` derived from working precision `u` and problem size
  `(n, m)`, Higham 2002, Eq. 3.4 & Eq. 4.4) every 10th step and at exact floating-point fixed-point
  stationarity up to `max_iter`, and returning `SinkhornResult(plan, marginal_error, converged,
  status)` with traced `int32` `substrax.solver.Status` codes (`SUCCESS`, `STALLED`, `MAX_ITERS`,
  `NONFINITE`).
  Supports 2D `(n, m)` and batched 3D `(batch, n, m)` costs, optional non-uniform, unequal-mass,
  or zero-mass padded marginals (including `+inf` costs on zero-mass rows/columns), traced and
  detached relative `regularization` (`None` or `relative_regularization=True` scaling by
  `stop_gradient(std(cost))`), `float64` preservation under `jax.enable_x64(True)`, `O(n * m)`
  reverse-mode memory via Jacobi-preconditioned symmetric Schur-complement implicit
  differentiation with `substrax.math.pow2_divisor` right-hand-side rescaling, unit-roundoff
  relative CG stopping, and zero ridge (Luise et al. 2018; Cuturi et al. 2022), and `NaN` tangent
  refusal via `substrax.solver.guard_unconverged_tangents` for unsuccessful statuses
  (`~is_successful(status)`).
- `calibrax.metrics.functional.variogram_score` (Scheuerer & Hamill 2015, registered in
  `MetricRegistry`): multivariate ensemble variogram score of positive order `p` with optional
  pairwise `feature_weights`, exact `O(N M D^2)` fair finite-ensemble variance correction
  (`fair=True`), `substrax.math.pow2_divisor` scale invariance, finite zero subgradients at tied
  components, and per-sample `mask`/`weights`/`reduction`.
- Element-wise `mask`, `weights`, `reduction`, and `axis` support on
  `calibrax.metrics.functional.brier_score`, preserving `float64` precision under
  `jax.enable_x64(True)` and neutralizing masked or zero-weighted non-finite elements before
  squaring.
- `calibrax.statistics.diebold_mariano_test` and `DieboldMarianoResult` (Diebold & Mariano 1995;
  Harvey, Leybourne & Newbold 1997): equal predictive accuracy test for serially correlated
  `h`-step-ahead forecast loss differentials with HLN small-sample Student-`t_{T-1}` scaling and
  either truncated rectangular or positive semi-definite Newey-West Bartlett long-run variance
  estimation.
- Contiguous time-series block resampling (`block_length`, `block_method="circular"|"moving"`) on
  `calibrax.statistics.bootstrap_interval` (Kuensch 1989; Politis & Romano 1992), preserving
  `jax.jit` compilation and `jax.lax.map(..., batch_size=...)` `O(batch_size * n)` memory scaling.
- Sample-level `mask` and `weights` support (plus `reduction` on additive scores) for
  `fair_crps`, `energy_score`, `spread_skill_ratio`, `ranked_probability_score`,
  `ensemble_ranked_probability_score` (`calibrax.metrics.functional.forecasting`), and `crps`
  (`calibrax.metrics.functional.regression`), with atomic per-sample exclusion sanitization and
  zero-overhead static fast paths when unmasked and unweighted.

### Security

- Upgrade locked `filelock` (`4.2.4 -> 4.3.3`) in `uv.lock` to resolve `CVE-2026-144333` through
  `CVE-2026-144405`.

### Changed

- `calibrax.metrics.functional.forecasting.ranked_probability_score` now validates
  `(*batch_shape, n_classes)` probabilities against `(*batch_shape)` integer targets (accepting
  1-D `(n_classes,)` with a scalar target, 2-D `(n_samples, n_classes)`, and batched leading
  axes while refusing mismatched shapes with `ValueError`) and registers in `MetricRegistry`
  with `MetricSignature.CUSTOM` rather than `MetricSignature.PREDICTIONS_TARGETS` so
  `MetricCollection.from_registry(domain="forecasting")` includes only same-shape
  `(predictions, targets)` forecasting metrics.
- `calibrax.metrics.functional.forecasting.fair_crps` and
  `calibrax.metrics.functional.regression.crps`: share a single per-sample ensemble CRPS
  module (`calibrax.metrics.functional._crps`) backed by an antisymmetric midrank
  `@jax.custom_jvp` pairwise spread reduction, eliminating `O(n_samples * n_members^2)`
  reverse-mode tape buffers (`19.53 GiB -> 0.19 GiB` XLA CPU HLO temp memory at `(1_038_240, 50)`
  `float32`) while preserving exact pairwise values and tie subgradients.

### Fixed

- `calibrax.statistics.nadeau_bengio_t_test` and `calibrax.statistics.diebold_mariano_test`:
  evaluate the constant-series cutoff in the ``float64`` working precision of the test arithmetic
  (``se_iid <= 10 * eps_64 * |mean_diff|``) via shared paired-test helpers in
  `calibrax.statistics._numerics`, preventing ``float32`` series with real differentials from
  collapsing to ``statistic = 0.0`` and ``p_value = 1.0``.
- `fair_crps`, `energy_score` (`calibrax.metrics.functional.forecasting`), and `crps`,
  `per_sample_relative_l2`, `relative_l2_error` (`calibrax.metrics.functional.regression`):
  rescale 1- and 0-homogeneous per-sample norms and differences unconditionally by each sample's
  exact normal power of two (`substrax.math.pow2_divisor`) so finite values across the full
  floating-point range up to `finfo(dtype).max` evaluate without intermediate overflow or
  subnormal flush-to-zero while preserving exact mantissas on ordinary inputs.
- `fair_crps`, `energy_score`, `spread_skill_ratio`, `ranked_probability_score`,
  `ensemble_ranked_probability_score` (`calibrax.metrics.functional.forecasting`), and `crps`,
  `relative_l2_error` (`calibrax.metrics.functional.regression`): atomically neutralize excluded
  sample slices across coupled forecast and target arrays when masked or when zero-weighted with
  any non-finite entry on that sample (`sanitize_sample_inputs`), validate per-sample `mask` and
  `weights` shapes against leading sample axes, and unify zero-variance `spread_skill_ratio`
  subgradients across unweighted and weighted paths.
- **Breaking:** `fair_crps`, `energy_score`,
  `spread_skill_ratio`, `ensemble_ranked_probability_score`, `ranked_probability_score`
  (`calibrax.metrics.functional.forecasting`), and `crps`, `per_sample_relative_l2`,
  `relative_l2_error` (`calibrax.metrics.functional.regression`) now promote working precision
  to at least `float32` regardless of `jax_enable_x64` (preventing `float16` pairwise overflow
  and `bfloat16` accumulation loss, returning `float32` on half-precision inputs across sibling
  callers `opifex` `core/training/trainer.py` `relative_l2_error` and `fluctifex`
  `evaluation/metrics.py` `fair_crps` and `spread_skill_ratio`, and accepting integer and Python
  `list` inputs) while preserving `float64` precision for `float64`, weakly typed float, and
  integer inputs when `x64` is enabled and keeping explicit `float32` inputs in `float32`.
- `calibrax.metrics.functional.sinkhorn_divergence`: preserve `float64` precision under
  `jax.enable_x64(True)` via `jnp.result_type(..., 0.0)` and accept traced 0-D `regularization`
  arrays instead of downcasting unconditionally to `float32`.
- `calibrax.metrics.functional.censored_coverage_bounds`: compute the upper coverage bound via
  the direct complement `mean((lower_pred <= observed_time) | (~event_indicator))` rather than
  `1 - mean((lower_pred > observed_time) & event_indicator)`, eliminating `float32` 1-ULP
  rounding inversions (`lower_bound > upper_bound`) on non-dyadic sample sizes while preserving
  exact bit equality when uncensored.
- `calibrax.metrics.functional.sequential_discovery_nauc` and `sequential_shortfall`: preserve
  `float64` precision via `jnp.result_type(..., jnp.float32)` when `jax.enable_x64(True)` is
  active instead of downcasting unconditionally to `float32`.

## [0.1.29] - 2026-12-03

### Added

- `calibrax.statistics.significance.holm_bonferroni_adjust`: JAX-traceable step-down
  Holm-Bonferroni (1979) FWER adjustment compatible with `jax.jit` and `jax.vmap`.
- `calibrax.statistics.sequential`: anytime-valid confidence sequences for bounded `[0, 1]`
  streams (`ConfidenceSequenceResult`, `empirical_bernstein_cs` following Howard et al. 2021
  and Waudby-Smith & Ramdas 2024 *JRSS-B* Theorem 2, and `hedged_betting_cs` following
  Waudby-Smith & Ramdas 2024 *JRSS-B* Theorem 3), implemented via `jax.lax.scan`.
- `calibrax.statistics.noninferiority`: host-side `float64` / SciPy
  `tango_paired_noninferiority` (`TangoNoninferiorityResult`, Tango 1998 constrained-MLE score
  test and inverted score confidence interval with exact binomial McNemar fallback for small
  discordant counts at zero margin) and `evaluate_promotion_policy` (`PopulationMetricOutcome`,
  `PromotionDecision`, `PromotionPolicyResult`, combining Berger 1982 IUT promotion with Holm
  1979 FWER rollback).

### Changed

- `calibrax.metrics._utils`: delegate `safe_root`, `safe_norm`, `scaled_norm`, `safe_hypot`,
  `floor_at`, `safe_asinh`, and `safe_divide` to `substrax.math` (`substrax>=0.1.44,<0.1.45`),
  replacing additive-epsilon `safe_divide` with exact zero-bias double-`where` division.
- `RELEASING.md`: align release cuts with nightly-only `macos.yml` execution rather than
  running a manual pre-tag macOS dispatch.

## [0.1.28] - 2026-12-03

### Added

- `h1_error` and `relative_h1_error`, with their per-sample forms `per_sample_h1_error` and
  `per_sample_relative_h1`: the H1 (Sobolev) error of a field from its values and gradients,
  `sqrt(sum_q w_q (e_q^2 + |grad e_q|^2))` as Firedrake's `errornorm(..., "H1")` defines it,
  evaluated by quadrature over each sample's points. `quadrature_weights` defaults to `1 / Q`,
  the mean over the points of a domain of measure 1; the relative form divides by the same norm
  of the target. Both are registered with a `CUSTOM` signature, since they take four arrays.

## [0.1.27] - 2026-12-02

### Changed

- The substrax dependency moves to the tested closed range `substrax>=0.1.43,<0.1.44`, in the
  package's dependencies and in the `modal` and `test` extras; the example-conformance hook runs
  from 0.1.43.

## [0.1.26] - 2026-12-01

### Changed

- The substrax dependency is declared as the tested closed range `substrax>=0.1.42,<0.1.43`
  (it was `==0.1.41`), in the package's dependencies and in the `modal` and `test` extras; the
  example-conformance hook runs from 0.1.42.

## [0.1.25] - 2026-12-01

### Changed

- The substrax dependency moves to `substrax==0.1.41`, in the package's dependencies and in the
  `modal` and `test` extras; the example-conformance hook runs from the same release.
- The `CodSpeed` workflow calls substrax's reusable `codspeed.yml`, pinned by commit, where it
  carried its own copy of the steps: the runner, walltime mode, the fork guard and the run of
  `tests/performance/` as tests when no CodSpeed credentials are set are the stack's one job now.
- The tests that wait for a sampling thread's first reading use
  `substrax.testing.waiting.wait_until`, which raises `TimeoutError` naming what was awaited;
  the deadline loop in `tests/factories.py` is removed.

### Security

- The lock takes mlflow 3.18.0, the release that fixes CVE-2026-53995 in the 3.17.2 it held;
  mlflow-skinny and mlflow-tracing follow, and python-multipart joins the lock.

## [0.1.24] - 2026-11-29

### Changed

- The substrax dependency is pinned exactly, `substrax==0.1.40`, in the package's dependencies
  and in the `modal` and `test` extras, where it was a floor of 0.1.36; the example-conformance
  hook runs from the same release.

## [0.1.23] - 2026-11-24

### Changed

- The documentation's blocks are collected and run by Sybil, one test item per block, each page in
  one namespace and in page order (`tests/doc_examples.py`, collected through the root conftest;
  `docs` joins `testpaths` and the CI test command). A page keeps its preamble, its patches of
  external side effects, a temporary working directory and closed figures, and now restores the
  metric registry when it ends. pytest-randomly would sort a page's blocks by node id, so the
  root conftest restores page order after it; a test holds that premise. A census test counts
  every `python` fence at any indentation and fails when one is not collected.
- `.python-version` pins 3.12, the oldest Python the package supports, so `./setup.sh` and
  any uv command without `--python` build on it rather than on the newest interpreter
  installed (a free-threaded 3.14 on one development machine).
  Every CI job with a Python matrix sets `UV_PYTHON` to its matrix version, which the pin
  would otherwise override for its uv commands.
- CI runs `tests/` in four pytest-split shards per Python on ubuntu, balanced by the committed
  `.test_durations` and seeded with the run's id, and the documentation unsplit in shard 1, since
  a page's blocks share one namespace. The 80% floor (`[tool.coverage.report] fail_under`) moves
  from the test job to a coverage job that combines every shard's data; coverage stores relative
  paths so it can combine a macOS run's on ubuntu. A shards job fails when the four groups do not
  partition the collection. macos.yml's call keeps one test job per Python.
- **Breaking:** `CompilationProfiler`'s compilation times cover tracing, lowering and XLA
  compilation only. The wrapper compiles with JAX's ahead-of-time `lower(...).compile()`, whose
  executable serves the call that follows, so the first run of the program is no longer timed
  as compilation; a program whose run took one second recorded at least one second of
  "compilation". A failure while the program runs is no longer logged as a compilation failure.
  `avg_compilation_time_ms` and `max_compilation_time_ms` read lower wherever a first run was
  slow.

### Fixed

- The timing examples teach the default wait. `TimingCollector` waits for each batch's whole
  result with `jax.block_until_ready`, but its docstring still asked for a `sync_fn` calling the
  array-only `.block_until_ready()` method, written before that default existed. The
  pytest-integration guide's pytest-benchmark example synced on a new `jnp.array(0.0)` and ran
  the forward pass in `count_fn`, outside the timed region, so it timed nothing it showed; its
  store example timed unsynced work with `perf_counter`. The distributed guide repeated the
  unrelated sync. The examples now time through `process_fn` or `time_calls`, and a test checks
  that every leaf of a nested result is ready when the default sync returns.
- Every CodSpeed benchmark waits for its result (`jax.block_until_ready`). CodSpeed measures in
  walltime mode, and an eager JAX call returns before its work is done, so nine benchmarks timed
  dispatch plus whatever queued work overlapped it. `test_spearman_weighted_performance` read
  3.8 to 5.3 ms across seven runs of identical source on the same runner type, and flagged
  version-only commits as regressions. A test fails on any benchmark call that does not block.
- The documentation's Python blocks indented inside admonitions now run in the suite. The
  documentation test matched fences at column 0 only, so ten of the 153 blocks under `docs/`
  never ran, and two of them could not: the `nnx.jit` adapter tips in
  `getting-started/concepts.md` and `user-guide/adapters.md` used an undefined model and raised
  on the refused bound-method form. Both now run.

## [0.1.22] - 2026-11-24

### Added

- `nadeau_bengio_t_test` (`NadeauBengioResult`) in `calibrax.statistics.nadeau_bengio` and
  `rm_tukey_hsd` (`RepeatedMeasuresTukeyResult`, `TukeyPairwiseComparison`) in
  `calibrax.statistics.tukey` (re-exported from `calibrax.statistics` and
  `calibrax.statistics.significance`) for variance-corrected resampled paired t-testing (Nadeau and
  Bengio 2003) with working-dtype Higham (2nd ed., Eq. 3.4) zero-variance bounds and
  cancellation-free Student-t ROPE posteriors (Benavoli et al. 2017), plus two-way
  repeated-measures ANOVA + simultaneous Tukey HSD model tiering across shared benchmark splits
  (Ash et al. 2025) with frequentist `TukeyPairwiseComparison.significant` (`p_value < alpha`,
  matching `statsmodels`) and simultaneous-interval TOST equivalence
  `TukeyPairwiseComparison.is_practically_equivalent` (`ci_lower >= -rope and ci_upper <= rope`,
  Schuirmann 1987).
- `calibrax.statistics.ranks` (re-exported from `calibrax.statistics`) with `decimal_fraction`,
  `conformal_quantile_rank`, `minimum_conformal_calibration_size`, `conformal_plus_ranks`,
  `screening_cutoff_count`, `farey_floor_rational`, and `discrete_bh_count_thresholds` for exact
  host-side decimal probability-to-rank conversion and discrete Benjamini-Hochberg count thresholds.
- `reverse_kaplan_meier` in `calibrax.metrics.functional.survival` (and
  `calibrax.metrics.functional`) for log-space left- and right-continuous censoring survival
  estimation over simultaneous risk sets at arbitrary query times.
- `eager_scalar_float` and `validate_scalar_numeric` (with `allow_traced=False` static
  hyperparameter enforcement) exported from `calibrax.core`.
- `method="bca"` on `bootstrap_interval` in `calibrax.statistics` for bias-corrected and
  accelerated bootstrap confidence intervals (Efron 1987) with vectorized leave-one-out jackknife
  acceleration, `batch_size` memory bounding, and `jax.jit` compilation support.
- `null_proportion_regime` (`"marginal_null"` default, `"joint_iid"` opt-in) on
  `conformal_fdr_selection` in `calibrax.metrics.functional.calibration`.

### Changed

- Raise the minimum supported dependency floors to `flax>=0.12.10` (`flax 0.12.9` subclasses
  `jax.experimental.hijax.HiPrimitive`, exported only up to `jax 0.11.1`, whereas `0.12.10`
  selects the primitive name dynamically on `jax>=0.11.2`) and `substrax>=0.1.36`, adding
  source-level contract checks over Flax NNX rules, installed framework premises, and import-time
  side effects.
- **Breaking:** `enrichment_factor` treats `fraction` as a static scalar hyperparameter
  (`static_argnames=("fraction",)` under `jax.jit`, raising `TypeError` on JAX tracers) and
  evaluates `k = min(N, max(1, ceil(N * decimal_fraction(fraction))))` in exact decimal rational
  arithmetic (Riniker and Landrum, *J. Cheminf.* 2013), avoiding IEEE-754 binary float overshoot on
  exact decimals such as `(N=100, fraction=0.07) -> 7` while agreeing with RDKit `CalcEnrichment`
  on the tested cases where float multiplication does not overshoot an integer.
- **Breaking:** `conformal_fdr_selection` treats `q` as a static scalar hyperparameter
  (`static_argnames=("q",)` under `jax.jit`, raising `TypeError` on JAX tracers), evaluates
  Benjamini-Hochberg count thresholds from `decimal_fraction(q)` via `discrete_bh_count_thresholds`,
  and normalizes conformal p-values by `1 + n_cal_null` when `cal_null_mask` is supplied
  (`null_proportion_regime="marginal_null"`, Bates et al., *Ann. Stat.* 2023), returning all-`False`
  when zero calibration nulls exist; Jin and Candes (*Biometrika* 2023) joint-exchangeable
  `1 + n_cal` scaling remains available via `null_proportion_regime="joint_iid"`.
- **Breaking:** `uno_c_index` weights comparable event pairs by `G_hat(T_j-)^{-2}` using the
  strictly left-continuous reverse Kaplan-Meier estimator `reverse_kaplan_meier(...,
  left_continuous=True)` evaluated over the full risk set `sum(T >= t)` in log-space (Uno et al.,
  *Stat. Med.* 2011; R `survival::survfit(Surv(time, 1 - status))`), changing numerical values when
  events and censorings tie or follow earlier censorings.
- **Breaking:** `harrell_c_index`, `uno_c_index`, and `censored_coverage_bounds` return `NaN` (or
  `(NaN, NaN)`) when `event_indicator` contains values outside `{0, 1}`.
- **Breaking:** Unweighted `pearson_correlation`, `spearman_rank_correlation`, `kendall_tau`, and
  `concordance_correlation` return `NaN` when both inputs are empty `(0,)` (matching their
  weighted paths) and raise `ValueError` when input element counts differ.
- **Breaking:** `classwise_ece` pools calibration bins across all leading dimensions of
  `(..., n_classes)` predictions matched against `(...,)` targets (use `jax.vmap` for per-batch
  values), infers `num_classes` from `predictions.shape[-1]` when omitted, and raises `ValueError`
  when an explicit `num_classes` disagrees with `predictions.shape[-1]`.

### Fixed

- `benjamini_hochberg_adjust`, `conformal_fdr_selection`, `harrell_c_index`, `uno_c_index`, and
  `censored_coverage_bounds` convert Python sequences (`list`, `tuple`) before resolving
  floating-point output dtypes, and `conformal_fdr_selection`, `uno_c_index`, `alpha_investing`,
  `bedroc`, and `enrichment_factor` validate concrete 0-D NumPy and JAX scalar parameter bounds
  consistently with Python scalars.
- `enrichment_factor` and `bedroc` propagate `NaN` scores, relevance labels, and parameters to
  `NaN` and preserve floating-point input precision.
- `harrell_c_index`, `uno_c_index`, and `censored_coverage_bounds` propagate `NaN` inputs, score
  tied `+inf` or `-inf` predictions as `0.5`, and preserve floating-point input precision.
## [0.1.21] - 2026-11-19

### Changed

- **Breaking:** `Registry.register` refuses a name the registry already holds with
  `DuplicateRegistrationError` (a `ValueError`, exported from `calibrax.core`), keeping the item
  registered first; it overwrote silently before, although its docstring called the name unique.
  The refusal covers every registry built on it: `SingletonRegistry`, `BenchmarkRegistry`,
  `MetricRegistry`, `register_benchmark` and `register_metric`, built-in metric names included.
  To replace an item, `remove` its name, then register the new one.

## [0.1.20] - 2026-11-16

### Added

- `benjamini_hochberg_adjust`, `alpha_investing` (`AlphaInvestingResult`), `statistical_power`,
  and `minimum_detectable_effect` in `calibrax.statistics`, plus `conformal_fdr_selection`,
  `false_discovery_proportion`, and `empirical_power` in `calibrax.metrics.functional.calibration`
  for finite-sample selective-conformal FDR control (Jin and Candes 2023), online sequential mFDR
  control (Foster and Stine 2008), and exact non-central Student-t power/MDE calculations.
- `harrell_c_index`, `uno_c_index`, and `censored_coverage_bounds` in
  `calibrax.metrics.functional.survival` (`survival` domain) for interval/right/left-censored
  concordance, simultaneous risk-set Kaplan-Meier IPCW concordance (Uno et al. 2011), and
  observable lower/upper one-sided coverage bounds.
- `bedroc`, `enrichment_factor`, `sequential_discovery_nauc`, and `sequential_shortfall` in
  `calibrax.metrics.functional.ranking` for tie-averaged Boltzmann early recognition (Truchon and
  Bayly 2007), cutoff enrichment factor, and oracle-normalized sequential discovery trajectories.
- `mean_error` in `calibrax.metrics.functional.regression` (`MetricDirection.INFO`) for signed
  prediction bias `E[predictions - targets]`, with `mask` and `weights` support, `NaN` on empty
  selections, finite derivatives across excluded non-finite values, and inclusion in the fused
  `calculate_all` regression suite.
- `compare_calls` and `CallComparison` in `calibrax.profiling` for counterbalanced ABBA paired
  microbenchmarking with `jax.block_until_ready` synchronization, per-round paired differences,
  speedup ratio, and exact two-sided sign-flip randomization p-values, plus `CallTiming.from_dict`.
- `FlopsResult.to_dict` and `FlopsResult.from_dict`, `XLAOptimizationResult.fused_kernels`, and
  `static_argnums`, `static_argnames`, and keyword-argument support across `FlopsCounter.count`,
  `CompilationProfiler`, `RooflineAnalyzer.analyze_operation`, and
  `TimingCollector.measure_compilation_time`.

### Fixed

- `CompilationProfiler._input_signature` hashes full PyTree structure and dynamic leaf `(shape,
  dtype)` across positional and keyword arguments (plus NNX graph state), fixing false cache-hit
  counts when PyTree leaves or keyword arrays change shape or dtype.
- `FlopsCounter`, `CompilationProfiler`, `RooflineAnalyzer`, and
  `TimingCollector.measure_compilation_time` stage stateful `flax.nnx.Module` instances and bound
  methods without raising `TraceContextError` or mutating live module variables during static
  lowering, and `RooflineAnalyzer` traverses nested PyTree inputs cleanly.
- `MemoryOptimizer.analyze_pipeline_memory` waits for asynchronous JAX outputs with
  `jax.block_until_ready` before sampling peak RSS and releases the result before post-GC
  measurement.
- `analyze_complexity` lowers Flax NNX modules on abstract `ShapeDtypeStruct` inputs via
  `FlopsCounter` and lowered HLO inspection instead of running an eager forward pass or estimating
  operations from `input_shape` alone, preserving stateful `BatchNorm` and `Rngs` variables and
  surfacing incompatible input shapes immediately.
- Unweighted `pearson_correlation` guards both sum-of-squares roots with `safe_root`, matching
  `_weighted_pearson` so differentiating at a constant input returns finite values rather than
  `NaN`, with `0` ULP forward change against unit-weighted `pearson_correlation`.

### Changed

- `safe_root`'s order-2 square-root branch runs through an `@jax.jit(inline=True)` kernel, matching
  upstream `jnp.sqrt`: an eager call dispatches as one compiled executable (6 Python frames against
  186) while outer `jit`, `vmap` and `grad` inline the HLO with zero subcomputation calls and
  unchanged fusion counts.

### Removed

- **Breaking:** Removed `calibrax.metrics.plugins.scientific` (`chemical_validity`,
  `binding_affinity_metrics`, `conformational_diversity`) and the empty `calibrax[scientific]`
  extra so chemistry and structural-biology domain metrics live in domain packages rather than L0.

## [0.1.19] - 2026-11-16

### Fixed

- **Breaking:** `seismic_wasserstein2_misfit` sorted each trace's envelope density by value and
  compared the sorted values, which discards where the energy arrives: a trace shifted by any
  number of samples scored 0 (a 10-sample shift of a Ricker trace read 0 where W2^2 is 100
  samples^2). It now computes, for each trace, the quadratic Wasserstein distance of Engquist,
  Froese & Yang (2016, eq. 13) and Yang et al. (2018, eqs. 28-29),
  `int_0^1 |F^-1 - G^-1|^2 dz`, exactly: each sample is the mass of its cell, the inverse CDFs
  interpolate linearly between samples (Yang et al. 2018, p. R49), and the squared quantile gap
  is integrated between the two CDFs' merged knots, as POT's `wasserstein_1d` merges them. A shift
  by `s` samples scores `s^2`, and sub-sample shifts converge at second order in `dt`. The
  gradient is JAX's own, so `jax.jvp` and `jax.jacfwd` apply as well as `jax.grad`. The CDF gap
  is carried as a cumulative sum of the mass difference rather than taken between two CDFs near
  1, which in float32 lost about 2,600 ulp where the result now holds within 41. The density
  follows Engquist & Yang (2022, eq. 4.1), `(sigma(f) + c) / S`, chosen by the new keyword-only
  `normalization`: `"linear"` (the default; `c` the l1 norm of all the targets, held fixed, as
  the authors set it) or `"softplus"` (`b` required, no default), with `c` and `dt` keyword-only
  too. A linear density that goes negative, and all-zero targets, score NaN. The misfit is no
  longer registered symmetric, since its `c` comes from the targets, and the docstring no longer
  cites Metivier et al. (2016), whose misfit is W1.

## [0.1.18] - 2026-11-15

### Added

- A `seismic` domain of seven misfits for full-waveform inversion, each a differentiable scalar:
  `seismic_l2_misfit`, `seismic_l2_misfit_normalized`, `seismic_relative_model_misfit`,
  `seismic_cross_correlation_misfit` (1 - max normalized cross-correlation, shift tolerant),
  `seismic_velocity_ssim_misfit` (1 - SSIM at the targets' range), `seismic_wasserstein2_misfit`
  (squared 1-D W2 on normalized envelopes, Metivier et al. 2016) and `seismic_soft_dtw_misfit`
  (the soft-DTW divergence, Cuturi & Blondel 2017, Blondel et al. 2021). Soft-DTW sweeps the
  table's anti-diagonals, `2 n - 1` vectorized steps where a cell-by-cell recursion takes `n^2`:
  the jitted gradient for one 256-sample trace on one CPU took 6.9 ms, where the cell-by-cell
  form it replaces took 1,157 ms (best of 3, compiled at that shape first). The registry holds
  147 metrics in 21 domains.

### Changed

- The CodSpeed benchmarks run on one machine type, CodSpeed's arm64 Graviton macro runner
  (`codspeed-macro-arm64-graviton-ubuntu-22-04`), in walltime mode, in place of simulation on
  `ubuntu-latest`, whose varying CPUs made `test_spearman_unweighted_performance` read about
  66 ms or 86 ms by runner and flagged regressions and improvements no change had made. The job
  never runs for a fork's pull request, and each run records the machine it measured on.
- The version is declared once, as `version` in `pyproject.toml`, and `calibrax.__version__`
  reads it from the installed package's metadata. It was read from `src/calibrax/__init__.py`
  by hatch, which uv does not watch, so an editable install could report an older version than
  the source declared.
- `ssim` takes `max_val` as an array as well as a float, so a dynamic range read from the data
  traces under `jax.jit`.
- `grassmann_distance` reads each basis's rank from the singular values of its QR factor `R`
  (`p x p`), which the basis shares, in place of an SVD of the `n x p` basis; the rank decision
  is unchanged. Jitted on an RTX 4090 shared with another process, best of three interleaved
  rounds, a (4096, 32) pair went from 3.68 ms to 2.30 ms and its gradient from 4.48 ms to
  2.99 ms, and a (16384, 64) pair from 9.88 ms to 7.17 ms; below about (1024, 16) launch
  overhead dominates and the two agree within noise.
- calibrax requires substrax 0.1.27. The `test` extra brings `substrax[notebooks,testing]`, the
  notebook tools and shared example tests the examples use, in place of the `jupytext` and
  `ipykernel` that `dev` declared.
- The Modal `examples` job runs each example as its notebook (`examples_mode = "test"`), installs
  the `test` extra beside `cuda12`, and names its per-example limit `command_timeout_seconds`, as
  substrax 0.1.27 requires. `[tool.substrax.examples]` sets each example's budget to 60 s, Bazel's
  "short" test timeout; the examples, as the shared guide shapes them, run in 1.9 to 5.5 s on one
  CPU.
- An example's notebook is written by `substrax-notebooks convert` alone: ruff skips
  `examples/**/*.ipynb` even when a hook names one (`force-exclude`), the nbQA hook, which only
  ever reached those notebooks, is gone, and `trailing-whitespace` leaves `docs/examples` to the
  page generator. A plain `pytest` leaves `tests/examples` to `substrax-notebooks test`, and
  `mkdocs build --strict` fails on a page the navigation leaves out.
- `tests/test_doc_examples.py` leaves `docs/examples` to `substrax-notebooks`: a generated page
  repeats its example's code, which `substrax-notebooks test` runs in its own invocation.
- The examples drop their number prefix (`examples/metrics/quickstart.py`, not
  `01_quickstart.py`), as the shared guide names them; the docs navigation sets the reading order.
- Examples follow the shared guide's skeleton (metadata table, Overview, Learning Goals, Setup,
  numbered Implementation steps, Results with `main()`'s run, Next Steps), carry the prose their
  hand-written pages held, and `main()` returns the values it prints. Each page under
  `docs/examples` is generated by `substrax-notebooks page` from a run of the example's notebook:
  quickstart, regression_deep_dive, classification, distances, composition, image_quality,
  metric_learning, manifold_graph.
- Examples meet the rules the rest of the code does. ruff exempts `examples/**/*.py` from only
  the four rules the guide's format breaks (D212, D415, E402, T201), where it exempted
  `examples/*` from six, C901, PLR0915 and every T20 rule among them; pyright, bandit,
  interrogate and pydoclint check `examples/` in pre-commit and in the CI, Quality Checks, Build
  Verification and Security workflows. coverage's omit drops `examples`, which `source = ["src"]`
  never reached.
- A commit checks each changed example against the shared guide's source rules (substrax's
  `example-conformance` hook at v0.1.27), and CI runs the examples through substrax's reusable
  `examples` workflow: on a pull request the ones the change reaches, on a push to main and on
  macos.yml's nightly call every one.
- Every warning fails the test that raises it (`filterwarnings = ["error"]`). The suite ran with
  `--disable-warnings` and six class-level ignores, among them every jax `DeprecationWarning`
  and the warning that a GPU is present without a CUDA jaxlib, so a deprecated `Variable.value`
  in a test, an unclosed-figure leak and a scipy 0/0 had warned on every run unseen. With those
  fixed and sklearn's one expected warning asserted, the 3,120 tests raise none.
- The examples overview lives once, at `docs/examples.md`, first in the docs' Examples section:
  the examples by the guide's tiers, what each covers, and how to run one. The README links to
  it in place of its own table, whose Beginner, Intermediate and Advanced levels the guide no
  longer uses.

### Removed

- `scripts/jupytext_converter.py`, `.jupytext.toml` and the Documentation Design Framework
  (`docs/contributing/example_documentation_design.md`). Examples follow substrax's
  [Writing examples](https://substrax.readthedocs.io/en/latest/guides/writing-examples/) guide,
  and `substrax-notebooks` converts, checks and pages them; `CONTRIBUTING.md`, the contributing
  overview and the docs navigation point there.
- `mkdocs-jupyter` and `mkdocs-ipynb` from the `docs` extra. No `plugins:` entry loaded either,
  and the example pages are Markdown that `substrax-notebooks page` writes.
- The getting-started guide's metadata table (Level, Runtime, Prerequisites), the Documentation
  Design Framework's format, which outlived the framework; its unmeasured "~5 min" runtime goes
  with it, and the prerequisites are a sentence of the guide.

### Fixed

- `lorentz_distance` is exactly 0 for identical points, with an exactly-zero gradient for a point
  against itself, where `arccosh(-<x, y>)` behind a `1 + 1e-8` clamp gave `1.0e-4`; and it keeps
  its accuracy far from the origin, where the arccosh form subtracted two terms of size
  `e^(a + b)` and lost every float32 digit for nearby points past radius ~10. It computes the
  cancellation-free hyperbolic-haversine distance ported from hyperbolix (MIT, commit 96aba05),
  with its overflow-free `safe_hypot`, `floor_at` and `safe_asinh`, and its norms rescaled by
  a power of two before squaring, as a spatial part passes 1.8e19 at geodesic radius 45 and its
  square would overflow float32. Only this distance pays that rescale; `safe_norm`, behind the
  Euclidean metrics, keeps its plain sum of squares.
- `poincare_distance` computed `arccosh(1 + 2t)`, which has an infinite derivative at 1 and
  rounds a close pair's `2t` into the leading 1: `d(x, x)` had a NaN gradient, a pair `1e-5`
  apart read 0 (true 2.2e-5), and two opposite points at radius 9 read 17.960 (true 18.000). It
  now computes hyperbolix's `2 asinh(sqrt(t))`, the same function without the cancellation
  (ported, MIT, commit 96aba05): exactly 0 with a zero gradient at `x = y`, float32-accurate for
  close and far pairs alike. hyperbolix's floor on `1 - c ||x||^2` replaces the `1e-8` guard, so
  a point on the boundary reads about 13.3 from the origin where it read 19.8, and one outside
  the ball about 14.7 where it read 0.
- `ultrahyperbolic_distance` computed `arccosh(-<a, b>)` behind a clamp for every pair, so a
  timelike-separated pair, whose distance is `arccos(u)`, and a pair no geodesic joins both came
  out near 0 (two orthogonal points on the (2, 2) manifold gave 1.0e-4, a point and itself
  6.9e-4 with a gradient of ~1774). It now follows the three regimes of Bengtsson's anti-de
  Sitter notes and Law & Stam (NeurIPS 2020, eq. 8): `arccosh(u)` for `u >= 1`, `arccos(u)` for
  `-1 <= u < 1`, each in half-angle form, exactly 0 with a zero gradient for a point against
  itself, and the (1, n) case is `lorentz_distance`'s computation. **Breaking:** where no
  geodesic exists (`u < -1`) it returns the broken-geodesic length `pi + d(-a, b)` (Law & Stam;
  QGCN), or NaN with the new static `disconnected="nan"`; a signature with no timelike
  coordinate, which has no points, or one that does not match the points' size raises
  `ValueError`. Its docstring no longer cites UltraE, which defines a different distance.
- `grassmann_distance` read the principal angles' cosines off `U^T V` whatever the bases, which
  holds only for orthonormal ones, so another basis of the same subspace moved the distance and
  broke its symmetry: `d(U, 0.5 U)` was 0 and `d(0.5 U, U)` 1.481, and two random bases gave
  1.561 and 1.658 against scipy's 1.739. It now orthonormalises each basis by QR first, as
  Bjorck and Golub's algorithm and `scipy.linalg.subspace_angles` do, so any basis of a
  subspace gives the same distance, with a finite gradient. **Breaking:** a basis spanning
  fewer than `p` dimensions (by `scipy.linalg.orth`'s tolerance), such as the zero matrix,
  which was at distance 0 from every subspace on one side and `sqrt(p) pi / 2` on the other,
  gives NaN, or with the new static `rank_deficient="ye_lim"` Ye and Lim's distance between
  subspaces of different dimensions (SIAM J. Matrix Anal. Appl. 2016), which counts each
  missing direction as a right angle and accepts bases of different widths. A non-matrix input,
  bases of different `n`, or by default of different widths raise `ValueError`.
- The classification example's calibration comparison taught the reverse of its claim: its
  "overconfident" model scored a lower Brier score (0.0063 against 0.0852) and ECE (0.0750
  against 0.2550) than its "well-calibrated" one, whose probabilities rose with the sample's
  index rather than its label. The two models now rank the samples the same way and differ
  only in confidence (0.2 and 0.8 against 0.02 and 0.98): the calibrated one scores an ECE of
  0 and a Brier score of 0.16, the overconfident one 0.18 and 0.1924, at the same accuracy.
- The image quality example said a second reference raises BLEU while it printed BLEU-4 of 0
  against one reference and against two: the second reference added none of the candidate's
  n-grams, and the candidate shared no 4-gram with either. The second reference now shares
  "cat sat on the", so BLEU-4 rises from 0 to 0.7071 and BLEU-2 from 0.7071 to 1.
- The metric learning example's classes sat so far apart (centroids about 8 to 11 apart against
  margins of at most 2) that no margin bound: the contrastive loss was the same at every margin,
  the triplet loss and its gradient were 0 at every margin while the example printed that every
  gradient norm was above 0, the semi-hard miner found nothing, and loosely and tightly
  clustered embeddings scored alike. With the centroids spread by 0.15 and the noise 0.1, each
  loss grows with its margin, every gradient is nonzero, the semi-hard miner keeps 7 of 8
  anchors, and the triplet loss falls from random (0.204) to loose (0.063) to tight (0) clusters.
- The manifold and graph example's "orthogonal complement" subspace was the zero matrix
  (`jnp.eye(4, 2, k=2)` has no nonzero entry), so its Grassmann distance printed 0, and every SPD
  pair included a multiple of the identity, which commutes with any matrix, so the two SPD
  distances it contrasts always agreed. The complement is now the last two axes (distance
  `sqrt(2) * pi / 2`), a subspace tilted by 30 degrees shows `pi / 6`, and a non-commuting pair
  and its congruence show the affine-invariant distance unchanged where the log-Euclidean one
  moves (1.988 to 1.535).
- The geometric metrics guide's second Stiefel frame, `jnp.eye(4, 2, k=1)`, had one nonzero
  entry, so it was no orthonormal frame and its distance from the first printed `sqrt(3)`. The
  frames are now `e1, e2` and `e2, e3`, at distance 2.
- Seven documentation examples wrote their stores and traces to absolute `/tmp` paths (the
  getting-started guide, the docs index and the CI, distributed, regression and storage guides),
  so every documentation test run left them in the shared `/tmp` and a reader's runs collided.
  They write under `temp/doc-examples/`, as the profiling and exporter guides already did, and
  `TraceLinker`'s docstring example traces to a relative directory.
- `paired_significance_test` on two identical samples warned `invalid value encountered in
  scalar divide`: with every difference zero none is left to rank, and scipy's
  `method="auto"` divided 0 by 0 before switching to the exact distribution. It now returns
  that exact answer, a p-value of 1 and a statistic of 0, without calling scipy.

### Security

- The lock takes the fixed releases of the three packages pip-audit reports across every extra:
  opentelemetry-api 1.45.2 (CVE-2026-126360), soupsieve 4.1.1 (CVE-2026-126190, fixed only from
  4.0.0, so no 3.x release carries it) and tornado 6.6.1 (CVE-2026-126347). opentelemetry-sdk and
  opentelemetry-semantic-conventions follow.

## [0.1.17] - 2026-11-06

### Changed

- macOS runs nightly rather than on every push to `main`. `macos.yml` runs the suite and the build
  on `macos-15` at 06:00 UTC when `main` has moved since the last green night (substrax's
  `main-moved` action), on demand, and on the release commit before its tag (`RELEASING.md`). A
  push or pull request tests and builds on ubuntu, and CI, like Quality Checks, stands every job
  down on a merge whose tree its pull request already tested with every check green.
- The release checklist lands the release through its pull request, runs the macOS workflow on
  the commit `main` then holds and fails on a red run (`gh run watch --exit-status`), and pushes
  only the tag. The CI cost rules are checked once for the whole stack rather than by a copy here,
  so `tests/ci/test_ci_cost_rules.py` is gone.

### Fixed

- `roc_auc` and `average_precision` give tied scores one point of their curve, as
  scikit-learn's thresholds do, so they no longer depend on the order of tied records. Before,
  four records scored 0.5 gave a ROC AUC of 1.0 or 0.0 depending on which label came first, and
  on tied scores either metric could differ from scikit-learn by up to 0.5. A positive and a
  negative with the same score now count as half a correctly ordered pair (the Mann-Whitney
  statistic with midranks), and average precision steps once per run of tied scores. On scores
  without ties the values are unchanged. **`roc_auc` is `NaN` when the targets hold one class**,
  where it is undefined, as scikit-learn returns; it gave 0.0 before. Both stay jittable and
  vmappable, and their gradient is zero, as before.
- `ResourceMonitor` ends its window with a reading, as `EnergyMonitor` does since 0.1.16, so
  peak RSS, memory growth and `duration_sec` reach the end of the block instead of stopping at
  the last sample. Both monitors now share one sampling loop, which takes the closing reading
  on the sampling thread after the stop signal (memory_profiler reads the same way), so no
  reading runs beside another. A sampling thread still alive after the bounded join raises
  `SamplingThreadStillRunningError` instead of returning as if the window had closed; before,
  `EnergyMonitor`'s closing reading could then race a reading still in progress.
- The ranking metrics (`ndcg`, `ndcg_at_k`, `mean_average_precision`, `precision_at_k`,
  `recall_at_k`, `mean_reciprocal_rank`, `hit_rate`) average over the orderings of tied scores,
  so they no longer depend on the input order of tied items: before, reordering the same tied
  items changed `ndcg` by up to 0.335. Each is its mean over every ordering of each tied group,
  in closed form (McSherry and Najork, ECIR 2008), as scikit-learn's `ndcg_score` computes NDCG;
  on untied scores the values are unchanged. `hit_rate` on a tied group straddling the cutoff is
  now the chance that a relevant item reaches the top `k`, between 0 and 1. On tied scores
  `mean_average_precision` differs from scikit-learn's `average_precision_score`, which takes one
  operating point per tied group rather than the mean over orderings.

## [0.1.16] - 2026-11-05

### Added

- `bootstrap_interval` takes `batch_size`, which evaluates the resamples in groups through
  `jax.lax.map`, so memory scales with `batch_size` times the data's length rather than with
  `num_resamples`. For a Spearman correlation over 2,778,200 rows, XLA's compiled memory analysis
  gives 1.64 GB of temporaries at `batch_size=10` whether there are 100, 1,000 or 10,000
  resamples, against 16.1 GB and 161 GB for the default at 100 and 1,000. `None`, the default,
  still evaluates every resample in one `jax.vmap`. Grouping moves a reduction's last bits by a
  few ULP (measured at most 3 on CPU and on an RTX 4090), so figures pinned exactly should be
  re-measured before adopting it.

### Changed

- `bootstrap_interval` draws each resample's indices from its own key: the key is split once
  per resample and each draws an int32 `randint` inside the mapped function, the design of
  jaxgsa's `resample_keys` and `draw_rows`. No `num_resamples` by length index array is built,
  and every batch size draws the same resamples. **The same key now gives different resamples
  than 0.1.15 did**, so intervals and samples computed from a fixed key change by Monte Carlo
  noise; figures pinned against 0.1.15 need regenerating.

### Fixed

- `EnergyMonitor` takes a last reading when its block ends, so CPU energy is the RAPL counter's
  increase from enter to exit and GPU energy and `duration_sec` run to the exit, as zeus's
  `end_window` reads the counters it began with. Before, both stopped at the last sample and
  left out up to one `sample_interval_sec` of the block; with one sample in the block, CPU
  energy read 0.5 J where the counter had risen 2 J.

## [0.1.15] - 2026-11-04

### Added

- `r_squared`, `pearson_correlation` and `concordance_correlation` accept `mask` and
  `weights`, bringing the ratio statistics
  under the semantics `reduce_values` already documents as meaning the same thing
  everywhere. Weighted R-squared centres `SS_tot` on the **weighted** mean of the targets,
  which is what `sklearn.metrics.r2_score(sample_weight=...)` does and what a weighted
  implementation most often gets wrong.
- `spearman_rank_correlation` accepts `mask` and `weights`, and its weights are **frequency
  weights**: a weight counts an element as observed that many times, so integer weights give
  Spearman's coefficient of the sample with each element repeated, the quantity SPSS computes
  for weighted cases (R's `expss` reproduces it by repeating rows) and SAS's `FREQ` statement
  means. Measured against `scipy.stats.spearmanr` on replicated samples over 360 tied
  fixtures, the worst float32 difference is 2.9e-07. The ranks are R Hmisc's `wtd.rank`,
  computed the way `jax.scipy.stats.rankdata` computes average ranks with cumulative weights
  in place of counts, and the coefficient is their weighted Pearson r; `wtd.rank` takes any
  non-negative weight, so weights need not be integers. Sampling or probability weights are
  not what these mean: `wCorr`'s convention for those does not reproduce replication. A mask,
  boolean or 0/1 float, is a 0/1 weight through the same ranks, so a kept infinity ranks among
  the kept elements and an excluded `NaN` reaches no rank. Jitted on an RTX 4090 the weighted path runs a
  1,000,000-element call in 1.40 ms and a `vmap` over 256 bootstrap count vectors of 56,658 in
  13.5 ms, which is what a fixed-shape bootstrap within a subset needs.
- `kendall_tau` accepts `mask` and `weights`, completing the ratio statistics. Its
  weights are **frequency weights**: tau-b is a statistic over pairs, so a per-element
  weight lifts to the pair weight `w_i * w_j` with nothing left to choose, and integer
  weights reproduce physically replicating each element that many times -- measured over
  60 fixtures, 20 of them with ties, to within 2.2e-16 of `scipy.stats.kendalltau`. No
  within-element tie term is needed: the pairs replication
  creates are tied in both variables, so they cancel from both tie corrections, and a
  test pins that because adding them back also reproduces replication.
- `r_squared_adjusted` accepts `mask` and `weights`. A mask changes `n`, because an
  excluded element is not an observation; weights do not, which is how `statsmodels`
  treats them -- `WLS.nobs` is the observation count, so a 40-point fit on statsmodels
  0.15.0 whose weights summed to 25.21 still reports 40. Taking `sum(weights)` as an effective sample size
  instead would make the penalty depend on the scale of the weights.

### Changed

- `tests/performance` benchmarks the unweighted paths of `pearson_correlation`,
  `concordance_correlation`, `spearman_rank_correlation` and `r_squared`, and the masked
  paths of `mse` and `relative_l2_error`, beside the `mse` benchmark it held. CodSpeed counts
  instructions, so each benchmark moves when an eager call's Python-level work moves, even
  where the compiled program is identical. Each calls its metric eagerly and asserts a value
  exact by construction. The fixtures are 10,000 elements: CodSpeed leaves system calls out
  of its simulation, allocation is what generates them, and every benchmarked path makes the
  same number of Python-level calls at 100,000, 10,000 and 2,000 elements.
- The Spearman benchmarks rank shuffled scores with 100 distinct values over 10,000 elements,
  against scipy's float64 answer, eagerly, with a mask, with integer weights, as a `jit(vmap)`
  over 16 bootstrap count vectors, and compiled. A sorted, tie-free input
  ranks by position and gives the sort nothing to do; with ties, ordinal ranks, ranks taken
  over the whole array and ignoring the weights each move the answer by more than ten times the
  tolerance, which a test asserts. The tolerance, `1e-6`, is above the worst float32 difference from scipy measured over
  120 fixtures of this shape, 1.73e-07.

- calibrax requires substrax 0.1.25, the release whose `substrax.testing.counted_calls`
  measures the Python-level cost of an eager call. The examples job's accelerator moves into
  its `resources` table (`resources = {accelerator = {kind = "L4"}}`), the form substrax
  reads since 0.1.19; the job-level `accelerator` key is refused there.

- A shape check compares the arrays a metric has already converted, so a passing check costs
  two attribute reads and no conversion: each input is converted once and its shape is
  never read on its own (`jnp.shape` beside a conversion pays twice for one fact on the eager
  path). The refusal is built only when a check fails, so it keeps one wording without a
  Python frame on the passing path. Measured per eager call, the checked metrics pay 0 to 4
  Python-level calls for the check, and no compiled program changes, since shapes are static
  under `jit` and `vmap`. `_prepare_arrays` takes a `dtype`, for the metrics that convert to
  float32, and `_validate_shapes` is gone: every caller now checks its converted arrays.

- **Breaking:** `r_squared_adjusted` moves from `calibrax.metrics.functional.statistical` to
  `calibrax.metrics.functional.regression`, and its registered domain moves from
  `statistical` to `general`. The public name is unchanged and
  `calibrax.metrics.functional` still exports it, but the module path and the domain a
  registry query returns it under both change, and no alias is left behind. It sits with
  `r_squared` because it is the same quantity with a degrees-of-freedom penalty and they
  share one implementation; `statistical` describes itself as holding correlation and
  agreement measures, which adjusted R-squared is not. The documented domain table had
  recorded the statistical domain as holding six metrics while naming five -- the unnamed
  sixth was this one. Verified speed-neutral: `calculate_all`'s metric set, its output keys
  and its median runtime are unchanged.
- R-squared is computed in one place. The formula existed three times -- in `r_squared`,
  inline in the fused regression suite, and again in `r_squared_adjusted` -- and only the
  first accepted weights, so weighting `r_squared` and then reading `r_squared_adjusted` on
  the same data returned a weighted number beside an unweighted one. All three now call
  `coefficient_of_determination`.
- **No existing result changes by a bit.** The shared core takes an unweighted path when
  neither `mask` nor `weights` is given, computing the expression the three copies already
  computed, down to the spelling of the residual: verified bit-identical over 240 cases
  (40 seeds x sizes 8/80/4096 x offsets 1/1e4). Weighting through a vector of ones instead
  would have moved the unweighted answer by up to 2.5 float32 ULP and left the compiled
  regression suite 4 fusions larger, so it is not what ships. The fused suite compiles to
  the same 118 fusions delegating as it did inline, and tests hold both invariants.
- The macOS jobs that pushes to `main` add to CI and the package build run on `macos-15`.
  GitHub retires the `macos-14` image on 2026-11-02 (actions/runner-images#13518), and its
  scheduled brownouts already cancel jobs that ask for it.
- The Security workflow audits every extra of the lock with substrax's `audit-lock` action, and
  Quality Checks no longer runs pip-audit. Both ran pip-audit on an environment synced with the
  `dev` extra, which never held the packages of the `docs`, `mlflow` and `wandb` extras.
  pip-audit leaves the `dev` extra: the action runs its own pinned copy.

### Fixed

- **Breaking:** `mel_cepstral_distortion` refuses a mismatched pair in the words every other
  metric uses. It already refused one -- it was the single metric of the forty-three that
  refuse whose message named neither argument nor contract -- but the `ValueError` came from
  inside its mel filterbank: `Incompatible shapes for broadcasting: shapes=[(12, 0), (12,)]`,
  reporting the shapes the filterbank had arrived at rather than the `(12, 1)` and `(12,)`
  the caller passed. Its docstring gives both inputs shape `(n,)`, so it takes the same
  `_prepare_arrays` preamble as its sibling `spectral_convergence` and now says
  `Shape mismatch: predictions (12, 1) vs targets (12,)`. Every refusing metric now gives
  one message, so a caller need not learn which metric refused them in which words.

  Values are unchanged across all 140 registered metrics, eager and jitted, with a control
  behind that: scaling this metric's own result by one part in a million moves exactly it and
  nothing else. The check costs 7 Python-level calls, 1.4%, and the compiled instruction
  count is unchanged at 51, the check being trace-time.

- **Breaking:** eighteen metrics refuse `predictions` and `targets` of different shapes
  instead of answering from a broadcast. `(n, 1)` against `(n,)` is not one sample described
  twice: the two broadcast to `(n, n)`, pairing every element of one with every element of
  the other, so the result is a square expansion of a vector comparison and nothing
  downstream can tell. Measured across the registry with each metric's own in-domain
  fixture, twenty metrics accepted that pair and returned a different number; the eighteen
  whose documented contract gives both inputs one shape now raise `ValueError`, as the
  twenty-four that already validated do.

  Three contracts, so three remedies. Nine metrics document the same shape for both inputs
  and validated nothing -- the four clustering measures, `spectral_convergence`, `psnr`,
  `ultrahyperbolic_distance`, and the two fairness ratios. Nine distances reach one shared
  helper, `_batch_or_single`, which dispatched on `a.ndim` and never compared `a` with `b`;
  the check goes there, and `mahalanobis_distance` now routes through that helper instead of
  carrying its own copy of the same dispatch. Four clustering metrics likewise share
  `_contingency`, so one check covers them.

  Four metrics are deliberately untouched: `ranked_probability_score`, `log_loss`,
  `balanced_accuracy` and `cohen_kappa` document a probability array against class indices,
  so differing shapes are their contract and refusing one would break the multiclass call
  each of them documents. A test pins that, so a later sweep for this defect does not
  "fix" them.

  `lorentz_distance` and `randers_distance` change error rather than value: a mismatch gave
  `IndexError` and `TypeError` from inside the arithmetic, and now gives the same
  `ValueError: Shape mismatch` as every sibling.

- **Breaking:** `r_squared_adjusted` refuses `predictions` and `targets` of different shapes
  instead of answering from a broadcast. `(n, 1)` against `(n,)` expands to `(n, n)`, pairing
  every prediction with every target, and the result is a goodness of fit for a sample that
  was never given: measured on six points, `-19.03` where the flat pair reads a number near
  zero, and on the registry's own fixture `-56.48` against `-0.48`.

  `r_squared` already refused it. The two are forms of one quantity and share one core, but
  the core takes arrays its callers have prepared, so each caller owns the validation:
  `r_squared` prepares with `_prepare_arrays` -- documented as "the standard preamble for
  regression, calibration, and similar metrics" -- and the adjusted form converted with a
  bare `jnp.asarray`. It now uses the same preamble, which is the whole change.

  Matching shapes are untouched, and the check costs nothing at runtime because it is a
  trace-time Python comparison: values are identical over 1,200 draws in each of five cells
  (unweighted, weighted, masked, masked-and-weighted, and an agreed 2-D shape), the compiled
  instruction and fusion counts are unchanged, and all 140 registered metrics are identical
  eager and jitted. Each of those negatives has a control behind it: perturbing the result by
  one part in a million moves all five cells and both cost rows.

  This is one instance of a wider class. Measured across the registry with each metric's own
  in-domain fixture, 24 metrics refuse a trailing axis, 33 accept it and return the same
  number, and 21 accept it and return a different one. Only `r_squared_adjusted` is fixed
  here, because the rest sit outside this change set and each needs its own decision about
  which shapes its contract admits; the measurement is recorded so the question is not
  re-derived.

- `r_squared_adjusted` reads `NaN` when `weights` sum to zero, as for any selection with no
  members. `n` counts observations and a zero weight leaves the observation in the sample,
  so the residual degrees of freedom stay positive there; the shared core reads `NaN` for
  the selection, and `NaN` passes through the degrees-of-freedom correction.

- `pearson_correlation` and `kendall_tau` report finite weight gradients at a degenerate
  selection. Their weighted denominators are square roots of weighted sums -- two standard
  deviations for Pearson, `untied_pairs` for tau-b -- and an empty selection or a constant
  input drives those sums to zero, where the plain root's derivative is infinite. Measured,
  `d/dw` came back non-finite in all 12 of 12 entries for both, at all-zero weights and with
  a constant input, including the entries for elements that were not the problem. Under
  `jit(vmap(grad))` over one soft weight vector per bin, a single empty bin made that whole
  row `NaN` beside the populated ones -- the per-bin applicability curve this feature exists
  for. Both now use the guarded root, whose derivative at zero is `0`, the convention
  `optax.safe_norm` follows and the one the value side of these statistics already used.

  No value changes, and that is a property of the two roots rather than a sample: the guarded
  root returns the same float as `jnp.sqrt` at every input except `-0.0`, which neither
  radicand can produce -- Pearson's is a sum of non-negative terms, and tau-b's is a product
  of differences `total - tied` where IEEE makes `x - x` equal `+0.0` and `tied <= total`.
  Were it reachable, the `+ _EPSILON` in both denominators erases the sign. Corroborated
  rather than established: 24 cells of 2,000 draws each over weighted, masked, both and
  unweighted paths, eager and jitted, are identical, as are all nine degenerate cells, and
  the weight gradient away from the singularity is bit-identical over 500 draws per
  statistic with zeros among the weights.

  The unweighted path is deliberately untouched. Tau-b's root was shared by both branches, so
  it now sits inside each: the unweighted branch keeps the expression it had, spelled
  identically, and only the weighted branch takes the guard. Nothing on the unweighted path
  can reach the singularity anyway -- `total_pairs` is a positive constant there and the tie
  counts are integers below it. Measured on the compiled module, the unweighted instruction
  count is unchanged for all three statistics (Pearson 104, tau-b 99, CCC 114), against 117
  for Pearson when the guard is applied to that branch, so the measurement can see such a
  change. All 21 compiled-metric fusion counts are unchanged. The weighted paths pay the
  guard: 13 instructions for Pearson and 4 for tau-b, the same with a mask, and 53 and 24
  respectively in the gradient.

  `concordance_correlation` needed nothing: its denominator is `var_a + var_b +
  (mean_a - mean_b)**2`, a sum of squares with no root, and it already reported 12 of 12
  finite weight gradients in the same measurement.

- At order 2, `safe_root` takes `jnp.sqrt` rather than `x ** 0.5`, so its eager value is the
  one its own compiled path produces. Jitted `pow(x, 0.5)` and jitted `sqrt(x)` agree on all
  1,000,000 float32 inputs tried, while eager `pow` lands one ULP away on 691 of them: the
  eager path therefore disagreed with the jitted path on the same call, which is what breaks
  an exact comparison between a jitted metric and an eager reference. The agreement is below
  HLO rather than in it -- the compiled module still names `power` before and `sqrt` after --
  so the graph is not byte-identical; what is unchanged is every fusion count and every
  jitted value.

  `-inf` moves with the root. IEEE defines `pow(-inf, 0.5)` as `+inf`, so a negative radicand
  of infinite magnitude read as *infinitely far apart* rather than as the domain error that
  every smaller negative already gave; it is now `NaN`, which is what `jnp.sqrt` and
  `numpy.sqrt` return. Measured, one call site can form such a radicand:
  `mahalanobis_distance` with a precision matrix that is not positive semi-definite and
  differences large enough to overflow. Every other site forms `+inf` or `NaN` there, where
  the power and the root already agreed.

  Eager is faster, `sqrt` being a hardware instruction where `pow` is a transcendental: on
  262,144 elements the eager call was faster in all five paired rounds, by a factor between
  1.7 and 2.5 depending on machine load. At eight elements the difference is inside the
  measurement's own noise floor, as is the jitted path at both sizes.

  Blast radius. `safe_root` has 11 direct calls on 10 lines, one of them `safe_norm`, and 17
  registered metrics reach it -- established by perturbing it and re-running the registry
  sweep, which moved exactly those 17. Across 60,000 draws over those metrics, 45 eager
  values moved (0.075%, matching the 691-in-1,000,000 rate) by at most 2 ULP, with no value
  becoming or ceasing to be `NaN`. Two ULP rather than one where a metric composes several
  roots: `hellinger_distance` takes three and `relative_error` two, so a one-ULP move in an
  inner root carries into the outer one. Jitted values are unchanged across all 140
  registered metrics and 16,000 further draws. Orders other than 2 keep the power path
  untouched, and an `order` that arrives traced -- `minkowski_distance` and
  `sliced_wasserstein` forward a caller's `p` -- also takes it, since the shortcut is chosen
  from the static Python value alone. Outside this repository, seismifex imports `safe_norm`
  (`src/seismifex/metrics/seismic.py:38`, used at 134 and 141), so its eager values can shift
  by the same at most 2 ULP while its jitted values cannot.

- A zero weight no longer destroys the element's derivative with respect to its own weight.
  `sample_weights` documents that gradients with respect to `weights` are supported, and
  substituting zero wherever the folded weight was zero took that derivative for a point
  moved to the origin: it read `0` instead of the element's contribution. Measured on a
  weighted `mse` sum at `w = 0`, the gradient was `[0, 0, 0]` where the correct value is
  `(p - t)^2`, and under a mean reduction one zero-weighted slot read `-0.030625` against an
  analytic `-0.008125`.

  `d/dw_i` of a weighted statistic is the element's influence, and evaluating it at `w_i = 0`
  is case deletion -- Jaeckel's infinitesimal jackknife, and what leave-one-out diagnostics
  compute. Sample-reweighting methods differentiate there too: Ren et al. (2018) initialise
  example weights at zero and take a meta-gradient step on them, so a zero weight is the
  configuration they evaluate at.

  **An element is replaced by zero when the mask excludes it, or when its weight is zero and
  its value is not finite.** A finite element carrying zero weight keeps its value, so its
  derivative is its contribution. The mask and the weights are therefore passed separately
  rather than folded first: a mask has to discard an element whose value is finite but whose
  square overflows float32, and a rule keyed on the folded weight alone leaves such an
  element in, after which `0 * inf` makes the masked result `NaN` and masking stops working.
  One cost follows, and it buys the gradient: a zero weight on such a value reads `NaN`. To
  discard an element, mask it.

  The design was taken from the evaluation library this substitution was modelled on, which
  sets masked values to zero for both the statistic and its weight. That is sound where
  nothing differentiates, and `tf.math.multiply_no_nan` goes further still, returning zero
  "even if x is NaN or infinite". Neither is sound for a differentiable metric.

  Nine sites carry the rule, each keeping its own fold shape: `coefficient_of_determination`
  and `excluded_difference` in `_utils`, `pearson_correlation`, `kendall_tau` and
  `concordance_correlation`, `relative_l2_error` over the sample axis,
  `softmax_cross_entropy` with the class axis restored, `rmsd` through its presence mask, and
  `perplexity`, whose single parameter is both mask and weights so a zero there stays the
  only way to drop a position. With a mask alone the rule is the mask: the `isfinite` test
  exists only for a zero weight, so it runs only where weights were given, and the
  substitution takes the arrays its caller has already converted. The element-wise losses (`mse`, `mae`, `huber_loss`,
  `charbonnier_loss`, and `rmse` through `mse`) zero their difference `p - t` once, since
  the hazard sits in the non-linear operation after it, so a masked loss compiles to one
  selection rather than one per input: on the CPU backend each selection before the
  reduction is a pass over memory of its own.

  Costs between 3 and 11 HLO instructions on the weighted paths, the worst case being a call
  that passes both a mask and weights, and `+0` on every unweighted path. Fusion counts are
  unchanged in all 21 measured cases, so the extra instructions fuse into existing regions.
  Alternatives were measured and rejected: one shared finiteness predicate across the arrays
  costs 17 rather than 11, because the cross-array dependency blocks a fusion that per-array
  predicates get; and gathering the masked-or-zero-weight lanes to test only those costs 72
  instructions and runs 38 to 264 times slower, since XLA evaluates every lane and the data
  movement dwarfs the test it avoids.

  Unaffected: all 680 unweighted answers stay bit-identical and every unweighted compiled
  graph keeps its fusion count.

- The default, unweighted path costs what it cost before the mask and weights arrived.
  Adding them put work on that path that compilation cannot absorb, because the eager path
  has no compilation: a helper re-converted arrays its caller had already converted, and the
  three correlation statistics built a vector of ones and multiplied through it to express
  "no weights".

  CodSpeed caught one of seven, reporting an 11.8% regression on
  `test_mse_large_vector_performance` -- the suite's only benchmark, which calls `mse`
  eagerly. Wall clock could not resolve it, at 6 microseconds on 92 inside a 7% noise floor,
  so the instrument used here is Python-level call counts per eager call: deterministic, and
  the quantity an instruction-count simulation is sensitive to. Against `main`:

  | unweighted call | before | after |
  | --- | --- | --- |
  | `concordance_correlation` | +192.2% | **+0%** |
  | `pearson_correlation` | +119.5% | **+0%** |
  | `spearman_rank_correlation` | +93.4% | **+0%** |
  | `r_squared_adjusted` | +28.9% | +3.8% |
  | `mse` (the benchmarked one) | +28.6% | +0.2% |
  | `r_squared` | +22.4% | +0.2% |
  | `relative_l2_error` | +7.4% | **+0%** |

  `spearman_rank_correlation` was meant to be the untouched control for the masking work; it
  regressed through `pearson_correlation` internally. Every unweighted compiled graph now
  matches `main` fusion for fusion -- pearson 35, concordance 37, spearman 161, `mse` 6,
  `r_squared` 18 -- and the masked paths are unchanged, carrying the substitution cost a
  caller opts into.

  The same change restores a guarantee that had quietly lapsed. Routing the unweighted path
  through a ones vector was not bit-neutral: `concordance_correlation` differed from the
  pre-weights implementation in 19 of 120 cases and `pearson_correlation` in 2 of 120, by up
  to 2 float32 ULP. **All 680 unweighted answers are now bit-identical to `main`.** This is
  the standard `coefficient_of_determination` was held to and these two were not.

  One consequence is recorded rather than hidden. `concordance_correlation`'s two paths can
  no longer agree bit-exactly, because its unweighted path is the `jnp.var`/`jnp.mean`
  expression it had before weights and its weighted path is a sum over a weight total, which
  are different float32 expressions -- removing `_EPSILON` from that total was measured and
  is not the cause. Over 2,160 cases they differ in 182 by at most 2.384e-07, four ULP at the
  value's scale, and the equal-weights test carries that measured bound with 4.2x headroom.
  `r_squared` and `pearson_correlation` keep the bit-exact assertion, being identical in all
  2,160. A discrepancy of this size existed either way: before, concordance agreed with unit
  weights and differed from the released value instead. A new test pins the unweighted path
  bit-for-bit against the pre-weights expression, so the loosened assertion is not the only
  thing standing guard.

- **Breaking:** a negative radicand is a domain error, not a zero. `safe_root`'s guard was
  `x <= 0.0`, which clamped any negative to `0.0`; it is now `x == 0.0`, so the guard covers
  exactly the singularity the function exists for and a negative yields `NaN`.

  Clamping was calibrax's own invention. Measured: `numpy.sqrt(-4.0)` is `nan` with "invalid
  value encountered in sqrt", `jax.numpy.sqrt(-4.0)` is `nan`,
  `scipy.spatial.distance.mahalanobis` with an indefinite inverse-covariance is `nan` (scipy
  1.17.0), `sklearn.metrics.pairwise_distances(metric="mahalanobis")` with that matrix is
  `nan` (1.8.0), and so is `sklearn.covariance.EmpiricalCovariance`'s squared distance. None
  of them raises and none clamps. `optax` cannot be consulted on it at all: every one of its
  safe helpers norms or squares its input first, so none takes an already-negative radicand.

  Raising is not available to a traceable primitive, which is a constraint rather than a
  preference. A Python branch on the value is `TracerBoolConversionError` under both
  `jax.jit` and `jax.vmap`; `jax.experimental.checkify` works but changes the return to
  `(err, value)`, which would propagate through all 24 call sites and every public metric
  built on them; and `jax.debug.print` is a host callback that cannot stop the computation.

  **Only `mahalanobis_distance` is affected, and only for a matrix that is not positive
  semi-definite.** Instrumenting `safe_root`'s own body -- the attribute patch used earlier
  sees only the `safe_norm` path, because five modules bind the name at import -- and running
  the declared suite records 18 distinct callers and **exactly one** negative radicand, which
  is the test that passes `-4.0` directly. No library path reaches it. Over 450 adversarial
  calls across all nine consumer modules, with magnitudes from 1e-20 to 1e20, identical and
  near-identical inputs, and ill-conditioned, singular and indefinite matrices, the only
  radicand that ever goes negative is `(a-b)^T S^-1 (a-b)`. A positive semi-definite matrix
  never does: over 200 trials per case, identical points give exactly `0` and points 1e-7
  apart give `+4.4e-14`, and scipy returns no `NaN` in 500 near-identical PSD pairs either.
  So the inputs this newly rejects are the ones every reference already rejects.
  `mahalanobis_distance` documents the requirement and its consequence.

  Re-swept across the nine modules in five input regimes, 124 rows: the 20 perfect-match
  rows are bit-identical, so the derivative-at-zero contract is untouched; the 26 `NaN` rows
  are bit-identical, that behaviour having landed in the previous commit; the 26 `tiny`
  (x1e-18) rows are bit-identical; and of the 26 ordinary and 26 `huge` (x1e18) rows, the
  one that moves in each is an indefinite-matrix Mahalanobis case. Note that an indefinite
  *matrix* does not imply a negative *radicand*: the fixture carried since the previous
  commit has a quadratic form of `+2.80` and is unaffected, which is why this change needed
  a second fixture, at `-23.75`.

  Costs nothing: the compiled HLO is 20 instructions before and after at 4,096 / 262,144 /
  1,048,576 elements, differing only in one `compare` whose direction goes `LE` to `EQ`, and
  fusion counts are unchanged across all 24 measured call paths.

- `safe_root` no longer turns a `NaN` into a perfect score. Its guard was
  `positive = x > 0.0`, selecting the *root* branch; `NaN` fails that comparison, so it took
  the zero branch and left as `0.0`. The predicate now selects the *degenerate* branch
  (`degenerate = x <= 0.0`), which `NaN` also fails -- landing it on the root side, where
  `NaN ** 0.5` is `NaN`.

  This restores the convention the docstring already cited rather than inventing one.
  Measured on optax 0.2.8, `safe_norm([nan, 1.0], 0.0)` returns `nan` while
  `safe_norm([0.0, 0.0], 0.0)` returns `0.0` with a zero gradient, because its predicate is
  `norm <= min_norm` and `NaN` fails `<=`. `calibrax.safe_norm` now matches on all three
  properties.

  Four metrics were affected, and the failure was silent in the worst way: `rmse`, `rmsd`
  and `pairwise_rmsd` reported `0.0` -- identical conformations, a perfect fit -- and
  `relative_l2_error` a plausible `0.681925`. The three `strict` xfails that recorded this
  are removed, and `pairwise_rmsd`, which the markers named but never asserted, gains its own
  test.

  The blast radius was swept rather than argued. The consumer set came from an AST map of
  every call site -- 24 of them, in `clustering`, `distance`, `divergence`, `forecasting`,
  `geometric`, `graph`, `manifold` and `regression`, plus `safe_norm` in `_utils` -- because
  patching `_utils.safe_root` and running the suite records only 11, the five modules that
  bind the name at import being invisible to it. Across 25 functions driven in three input
  regimes: **all 25 ordinary-input rows are bit-identical in value and gradient**, and **all
  20 perfect-match rows are bit-identical**, so the derivative-at-zero contract the function
  exists for is untouched. 24 of 25 `NaN` rows change, which is the point; the twenty-fifth
  is `pairwise_rmsd` on a fixture whose `NaN` sits at a masked-out atom, where the masking
  fix already neutralises it before the root is reached.

  A negative `x` was left clamping to `0.0` in that commit, with the question of whether it
  should raise or propagate deferred. It is settled in the entry above.

  Costs nothing. The compiled HLO is **20 instructions before and 20 after** at 4,096,
  262,144 and 1,048,576 elements, differing in exactly three lines: one `compare` whose
  direction goes `GT` to `LE`, and two `select`s with their operands exchanged. Fusion counts
  are unchanged across all 24 measured call paths, and a within-process alternating A/B puts
  every wall-clock ratio inside the noise floor. The obvious alternative,
  `jnp.logical_or(x > 0.0, jnp.isnan(x))`, compiles to 22 instructions, so flipping the
  predicate is the cheaper fix as well as the smaller one.

- An excluded element can no longer poison a metric, in value or in gradient. `mask` and
  `weights` promise that an excluded element "contribute[s] nothing to a sum and [is] not
  counted in a mean", and an element that turns the whole result into `NaN` contributes
  everything. Measured against the previous commit with a `NaN` at one excluded position,
  **sixteen of the seventeen metrics taking `mask`, `weights`, `mask_a` or `mask_b` failed**,
  in four distinct ways: most returned `NaN`; `mae` and `kendall_tau` were wrong in value
  with a finite gradient; `relative_l2_error` returned the *correct* value with a `NaN`
  gradient; and `rmse`, `rmsd` and `pairwise_rmsd` returned `0.0` -- a perfect score -- since
  `safe_root` takes `NaN` to zero. Only `spearman_rank_correlation` was already right.

  The cause is that `0 * NaN` is `NaN` under IEEE 754, so a zero weight does not neutralise
  a bad value in a product. The fix substitutes zero on the **inputs**, before any
  arithmetic reads them, rather than guarding the reduction: a `jnp.where` after the
  multiply repairs the number and leaves the gradient `NaN`, because `where` still
  differentiates the branch it did not take -- the worse state of the two, since a forward
  test then passes. This is the idiom `safe_root` already documents for the root at zero,
  citing the JAX FAQ and `optax.safe_norm`, and the design Google Research's
  `weatherbenchX` arrived at independently for the same problem, for the reason in its own
  comment: "avoids NaN * 0 -> NaN in cases where there are NaNs in masked positions".
  Threading `where=` into the reductions instead, as `optax` does, is rejected on
  correctness: measured, it returns the right value with a gradient of all `NaN`.

  The guarantee is about the **cotangent**, not merely finiteness, which is how PyTorch
  frames `ignore_index` -- an ignored target "does not contribute to the input gradient".
  All seventeen metrics now match the physical subset, have a finite gradient, and give the
  excluded slot exactly `0.0`. A caller passing neither parameter is unaffected: the
  substitution sits behind a trace-time branch, and 16 of 17 compiled fusion counts are
  identical to the previous commit, the exception being `pairwise_rmsd`, which has no
  unmasked path (56 to 62). Across 1,560 finite-input cases, every value is bit-identical;
  the only change is the sign of an already-zero cotangent at excluded atoms in `rmsd`
  (`-0.0` to `+0.0`, in 79 of 120 cases). Cost on the masked path is below this machine's
  measurement floor: timing the two trees in separate processes was discarded on its own
  control, which read 1.25x for a function whose HLO does not change, and a within-process
  alternating A/B puts the floor near six per cent, against which the substitution costs
  1.02x at 4,096 elements and between nothing and about fifteen per cent at 1,048,576.

  An **unmasked** `NaN` was left propagating everywhere except `rmse`, `relative_l2_error`,
  `rmsd` and `pairwise_rmsd`, which reach `safe_root`. That was filed as three `strict`
  xfails and is fixed in the entry below, which removed them.

- **Breaking:** `relative_l2_error` refuses a `mask` or `weights` that is neither a scalar
  nor shaped `(n_samples,)`, naming the expected shape. It is the one function whose mask
  is dimensioned against its output -- one value per sample, over a `(n_samples, *field)`
  input -- so it folds at the sample axis. A mask shaped like the field, such as
  `(n_samples, 1)`, was accepted and answered from an accidental outer product: on a
  `(4, 3)` fixture it returned 0.719671, the mean of a sixteen-element broadcast, where the
  masked mean is 0.874025.
- `calculate_all(metrics=None)` keeps the fused single-pass path when a custom metric is
  registered. It selected that path only when the general-domain same-shape metric names
  matched `_FUSED_REGRESSION_NAMES` **exactly**, which is stronger than the pass needs: the
  traversal pays whenever every metric it produces was asked for, and whether anything else
  was also asked for has no bearing on that. Because `register_metric` defaults to
  `domain="general"` and the default request is exactly those metrics, registering any
  custom metric -- the workflow the documentation shows -- abandoned the pass and dispatched
  all fifteen one at a time, with no error and no wrong answer. The condition is now a
  subset test and the extras are computed alongside the fused result, which also collapses
  two duplicated early-return branches into one loop. Measured at 4,096 points with only
  the gate differing: with a custom metric registered, the fused pass goes from not taken
  at 1.65 ms to taken at 1.02 ms; with none registered, unchanged. A narrower request still
  dispatches individually, which is cheaper there, and a test asserts that too.
- The documentation no longer leaks a metric into the process-wide registry. The
  `register_metric` example in `docs/user-guide/metrics-overview.md` is executed by
  `tests/test_doc_examples.py`, so running the suite left a `weighted_mse` metric registered
  in the `general` domain -- which, with `pytest-randomly` reordering every run, made any
  test asserting what the registry holds pass or fail on the seed. The example now removes
  its registrations in a following block, so it stays executed and verified rather than
  skipped, and the page gains a short "Removing a metric" section documenting how. Verified
  by executing every block of that page in a fresh interpreter with no test fixture in
  play: the general same-shape set is 14 before and after, and nothing is left behind.

- `mask` and `weights` broadcast against the input's own shape in every statistic that
  takes them. All six document the parameters as "broadcastable", but only `r_squared`
  behaved that way: `r_squared_adjusted`, `pearson_correlation`,
  `concordance_correlation`, `spearman_rank_correlation` and `kendall_tau` raveled their
  inputs and then broadcast against the **raveled** shape, so a mask shaped like a
  two-dimensional input raised `Cannot broadcast to shape with fewer dimensions` -- the
  shape a caller naturally has. They now fold the mask and weights at the input's shape and
  flatten alongside the data, which is what `reduce_values` does
  (`jnp.broadcast_to(weights, values.shape)`) and what `r_squared` already did. For `(8, 5)`
  data that accepts a `(8, 5)` mask, a length-5 row vector broadcast across rows, and a
  scalar, and still refuses a length-8 vector, which numpy cannot align either. Verified
  free on the one-dimensional path: identical fusion counts across all seven measured
  configurations (47, 55, 189, 50, 26, 18, 40) and identical values.

- A statistic over an empty selection reads `NaN`. With an all-false `mask` or weights
  summing to zero, `r_squared`, `r_squared_adjusted`, `pearson_correlation`,
  `spearman_rank_correlation`, `kendall_tau` and `concordance_correlation` have no sample to
  describe, and `NaN` is how numpy, scipy, scikit-learn, xarray, flax's and clu's metrics
  and R report one. It keeps an empty evaluation visible: under `vmap` over per-bin masks, an
  empty bin reads `NaN` rather than a number beside the real bins. A loss reduction keeps
  `0.0` for the same selection (`reduce_values`), so a differentiated objective stays
  finite. The guard keys on the **weight sum**, not on `SS_tot`: constant targets have no
  variance to explain but are still a sample. It selects with `jnp.where` around a finite
  value, so gradients stay finite, and only the weighted branches carry it, so the
  unweighted paths and the fused suite are untouched.
- `r_squared_adjusted` honours its documented `Range: (-inf, 1]`. The degrees-of-freedom
  correction `(n - 1) / (n - p - 1)` inverts once a mask leaves `n <= p + 1`, giving values
  above 1 (+19.66 at `n=2, p=2`) and about `-5.9e8` where the denominator is exactly zero.
  The statistic is undefined without a residual degree of freedom, so it reads `NaN` there,
  and the docstring says so. A parametrised test sweeps predictor and kept counts across
  the boundary.
- `huber_loss` and `quantile_loss` share one expression with the fused regression suite
  instead of two. The suite evaluates every entry at its registered default, and these two
  defaults were written twice -- once as the signature default and once inline. The inline
  copies were not merely duplicated but **algebraically collapsed**: Huber's linear branch
  read `|e| - 0.5`, which equals `delta * (|e| - 0.5 * delta)` only at `delta == 1.0`, and
  the quantile branches shared one coefficient, which holds only at `q == 0.5` where
  `q == 1 - q`. Replacing the literals with named constants would therefore have introduced
  a latent bug. Both are now elementwise kernels taking the residual pieces the callers
  already compute, so the fused path pays nothing: measured at 4,096 points, 124 fusions
  before and after, median runtime ratio 0.993, and all 14 fused values bit-identical.
  `HUBER_DELTA` and `QUANTILE_LEVEL` join `CHARBONNIER_EPSILON` and `CHARBONNIER_ALPHA` as
  the single declaration of each default. An audit of all 14 fused metrics found these three
  are the only ones carrying a numeric shape parameter.

- `calculate_all(metrics=None)` reaches the fused single-pass path again. It selects that
  path only when the general domain's same-shape metric names match
  `_FUSED_REGRESSION_NAMES` exactly, and falls back to dynamic dispatch silently otherwise.
  `charbonnier_loss` was registered under general with the same-shape signature but was
  absent from both the fused name set and the fused function, so the candidate set held 14
  names against the fused set's 13 and the default call had been dispatching metric by
  metric. Fusing it restores the fast path: **1.61 ms to 0.96 ms** at 4,096 points, same
  harness both sides, with identical output keys. It reuses the suite's existing `sq_diff`,
  so it adds one square root and one mean rather than a second pass, and it reads its
  defaults from `CHARBONNIER_EPSILON` and `CHARBONNIER_ALPHA` in
  `calibrax.metrics.functional.regression` so the fused copy cannot drift from the
  function's own defaults. Three tests keep it closed: the set equality that selects the
  path, the fused value against the function it replaces, and fused against dynamic
  dispatch on every metric. The fused function's docstring also claimed 12 metrics while
  returning 13; it now says 14 and returns 14.

### Removed

- Dependabot version updates: no bot opens dependency pull requests; dependency updates come
  from pull requests the maintainers open. Dependabot alerts are unaffected.

### Security

- The lock takes the fixed releases of the seventeen packages pip-audit reports across every
  extra: aiohttp 3.14.5, bleach 6.4.0, certifi 2026.10.23, filelock 4.2.4, fsspec 2026.9.0,
  gitpython 3.2.1, graphql-core 3.2.13, mistune 3.4.0, mkdocs-material 9.8.0, mlflow 3.17.2,
  multidict 7.2.1, opentelemetry-api 1.45.1, pillow 13.0.0, pymdown-extensions 12.3,
  soupsieve 3.0.4, virtualenv 21.14.13 and werkzeug 3.1.9. mkdocstrings moves to 1.0.8 with
  them: pymdown-extensions 12.2 and later need mkdocstrings 1.0.7 or later, and the docs did not
  build on 1.0.3. distlib, mkdocstrings-python, mlflow-skinny, mlflow-tracing, opentelemetry-sdk,
  opentelemetry-semantic-conventions and yarl follow.

## [0.1.14] - 2026-09-25

### Changed

- `AdapterRegistry` is generic in the adapter family it holds, `AdapterRegistry[AdapterT]`, and
  `adapt()` returns `AdapterT`. It returned the `Adapter` union whatever it held, so a library
  whose adapters share a base class (artifex's `NNXGenerativeModelAdapter`) could not return
  that base from its own `adapt_model` without a cast. `AdapterClass` takes the family as a
  second parameter, `AdapterClass[TargetT, AdapterT]`, and `register()` refuses a class outside
  the family. The default registry is `AdapterRegistry[Adapter]`, so `adapt()` and
  `register_adapter()` are unchanged for callers.
  `calibrax.core` exports `AdapterClass` and `Adapter`, which a consumer's registry is typed with.
- An adapter's `can_adapt` is a `TypeGuard[TargetT]`, not a `TypeIs[TargetT]`, and
  `NNXBenchmarkAdapter.can_adapt` returns `TypeGuard[nnx.Module]`. A registry acts only on
  acceptance, and an adapter may accept part of a type (modules with a given method); a
  `TypeIs` refusal would narrow the rest of that type away, which is false. `TypeGuard` is in
  the standard library, so calibrax no longer depends on `typing_extensions`.

## [0.1.13] - 2026-09-25

### Fixed

- `register_metric` returns the function it decorates typed as it was declared. It was typed
  `Callable[[MetricFn], MetricFn]`, so a type checker saw every decorated metric as the
  registry's generic `MetricFn` and every call as returning `jax.Array | float`, whatever the
  metric declared: a caller of a `-> float` metric failed its own `-> float` contract (artifex's
  `FIDMetric.compute`). It is now generic in the decorated type, as `profile_options` is.
- `spearman_rank_correlation` ranks tied values by their average rank
  (`jax.scipy.stats.rankdata`), as its docstring says and as `scipy.stats.spearmanr` does.
  It ranked by order of appearance, which biased every tied sample and made the coefficient
  depend on the order the pairs were given in.
- `kendall_tau` is the tau-b its docstring names: the concordance excess over
  `sqrt((n0 - n1) * (n0 - n2))`, which excludes the pairs tied in either variable. It divided
  by the pair count, tau-a, which understates the coefficient whenever a variable has ties.
- `RooflineAnalyzer` takes memory traffic from XLA's `bytes accessed` for the compiled
  executable, so the intermediates materialised between kernels count. It summed the input
  and output arrays only, which overstated arithmetic intensity (measured 85.3 against XLA's
  32.0 on `tanh(a @ b) @ b`) and could report a memory-bound operation as compute-bound.

### Added

- `FlopsResult.bytes_accessed`, XLA's `bytes accessed` for the analysed function, and
  `FlopsCounter.count(..., optimized=True)`, which analyses the compiled executable instead
  of the unoptimised HLO.

## [0.1.12] - 2026-09-21

### Added

- `calibrax.core.read_metadata_entry(kind, metadata, key, *, default=..., name=None)` reads one
  entry of a free-form field (a result's `metadata`, a run's `config`) as `kind`. An entry that
  is absent or recorded as `None` is `default`, and is refused naming its path when no default
  is given; a value of the wrong type is refused either way.
- `calibrax.profiling.resolve_hardware_spec(*, dtype)` returns the published spec of the visible
  devices, else their ceilings measured for `dtype`, measured once per dtype per process. It is
  what `RooflineAnalyzer(hardware_specs=...)` takes for a device `HARDWARE_SPECS` does not list,
  and `UnknownHardwareError` now names it.

## [0.1.11] - 2026-09-20

### Added

- `calibrax.statistics.summarize(samples)` returns a `SampleSummary` — `mean`, `median`, `std`,
  `minimum`, `maximum`, `cv`, `is_stable` — computed in `jax.numpy` and registered as a pytree,
  so it traces under `jax.jit`, maps under `jax.vmap` and differentiates under `jax.grad`. It
  draws no random number and takes no key. `calibrax.statistics.outlier_mask(samples, *,
  threshold)` returns the modified Z-score mask (Iglewicz and Hoaglin 1993) with the shape of
  the sample, so it traces too.
- `calibrax.core.read_metadata(kind, value, name)` reads a record's free-form value back as the
  type the caller expects, refusing anything else with the value's path in the message. Array
  scalars read as the numbers they hold, so `jnp.int32(8)` and `8` both read as `8`.
  `Metadata`, `MetadataValue` and `SupportsItem` are now exported from `calibrax.core`.

### Changed

- `StatisticalAnalyzer` is gone, and with it the only object in the library that carried a
  private PRNG key. It bundled a description, a bootstrap interval and outlier detection, so
  the two that need no randomness could not be reached without a key, and its `summarize`
  returned a different interval each call — the key advanced with every draw, making a report's
  interval depend on how many had been taken before it. The parts are now separate functions:
  `summarize` and `outlier_mask` for the deterministic ones, `bootstrap_interval(..., key=)` for
  the interval, which states the key it resamples with as JAX asks
  (`jax/docs/random-numbers.md`: "JAX avoids implicit global random state").
- `StatisticalResult` is replaced by `SampleSummary`, whose fields are `jax.Array`. It carries no
  `ci_lower`/`ci_upper`: an interval comes from `bootstrap_interval`, and a persisted record's
  interval lives on `Metric`. `min` and `max` are `minimum` and `maximum`, which shadow nothing.
- `MetadataValue` can be built into a validator: its array-scalar arm names one, so a type
  holding it — `dict[str, MetadataValue]` — is readable rather than raising
  `PydanticSchemaGenerationError`. The validator recognises an array scalar by the `item()` it
  carries, keeping a `jnp.float32` loss as the scalar it was, and keeps the record modules free
  of JAX.
- `calibrax.statistics.significance` says in the module what it is: SciPy's exact p-values run on
  the host and cannot be traced, unlike the rest of `calibrax.statistics`.

### Removed

- `BOOTSTRAP_CI_ALPHA`, which nothing read; `bootstrap_interval` takes `confidence`.

## [0.1.10] - 2026-09-20

### Added

- `mmd_squared_unbiased(x, y, *, kernel, bandwidth)`, the unbiased U-statistic `MMD^2_u` of
  Gretton et al. (2012, Lemma 6), negative about half the time between samples of one
  distribution and not clamped, as a two-sample test and KID use it; registered in the
  divergence domain.
- `calibrax.profiling.hardware.measure_hardware_spec(*, dtype, matmul_size, triad_length)`
  measures the default device's attainable roofline ceilings through XLA, an empirical
  roofline (the approach of LBNL's Empirical Roofline Tool): the peak is a square matmul's
  XLA FLOP count over its median time, the bandwidth STREAM's triad (three arrays moved)
  over its median time. It returns a `HardwareSpec` named `measured:<device kind>:<dtype>`,
  for a CPU or any accelerator `HARDWARE_SPECS` does not hold.
- `calibrax.statistics.bootstrap_interval(statistic, *data, key, num_resamples, confidence)`,
  the percentile bootstrap interval (Efron and Tibshirani 1993; `scipy.stats.bootstrap(method=
  "percentile")`, which the tests use as the reference) with arrays resampled together, every
  resample evaluated in one `jax.vmap`, and a `BootstrapInterval` result (`value`, `lower`,
  `upper`, `samples`, a pytree). The quantiles interpolate as `numpy.percentile` does, which is
  exact for equal neighbours where `jnp.quantile` is one float32 ulp off.

### Changed

- The metric registry states what each metric does, checked for all 139 by
  `tests/metrics/test_registry_conformance.py`: `is_jit_compatible` and
  `is_differentiable` have precise definitions (`jax.jit` reproduces the eager value;
  `jax.grad` in the first argument is finite and not identically zero), and each
  signature matches the function. Differentiability was claimed for 21 metrics whose
  first argument is labels, ranks or thresholded values (the clustering agreements,
  coverage, the fairness metrics, IoU, Dice, pixel accuracy, Kendall, Spearman and the
  ranking metrics) and denied for 7 with a gradient (Brier, ECE, MCE, ACE, classwise ECE,
  event reliability, Jaccard distance). `ndcg_at_k`, `precision_at_k`, `recall_at_k`,
  `hit_rate`, `r_squared_adjusted`, `randers_distance` and `ultrahyperbolic_distance` take a
  required keyword and are registered `CUSTOM`; `vendi_score` is `SINGLE_INPUT`. The
  clustering agreements are registered as `fn(predictions, targets)`, where they took the
  ground truth first, which swapped homogeneity and completeness in `v_measure`.
- Label-based metrics trace under `jax.jit` given a static label count: `num_classes` and
  `num_clusters` on the clustering metrics, `num_clusters` on silhouette, Calinski-Harabasz and
  Davies-Bouldin, `num_groups` on the four fairness metrics, and `num_classes` on
  `cohen_kappa` and `balanced_accuracy`; labels are then ids below the count, and an unused id
  takes no part. Without a count the labels are counted from the data, eagerly.
  `demographic_parity_ratio` is the lowest group selection rate over the highest.
- `adaptive_calibration_error` returns a `jax.Array` and runs under `jax.jit` and `jax.grad`:
  its equal-mass bins depend only on the sample count, so they are fixed at trace time; it
  returned a Python float from a loop over the bins.
- `HardwareSpec.tensor_core_shapes` for the A100, H100 and RTX 4090 are the CUDA warp matrix
  (WMMA) shapes for bf16 (16x16x16, 32x8x16, 8x32x16) and tf32 (16x16x8), which the CUDA C++
  Programming Guide lists for compute capability 8.0 and higher; the A100 listed two of
  them, the H100 one and the RTX 4090 none, with no recorded source.
- `bleu(candidate, references)` takes `references` as a `list[str]`, a `list[list[str]]` or a
  mix, where the annotation admitted only `list[str | list[str]]` (a list is invariant, so a
  plain `list[str]` did not type-check). A bare string is still refused, since it would read
  as one reference per character.
- pyright checks `tests/` as well as `src/` in the pre-commit hook and in CI, with missing
  imports, incompatible overrides and function member access reported; ruff's `ANN` rules,
  `ANN401` (no `Any`) among them, apply to the tests too.
- Requires `substrax>=0.1.14` and `pydantic>=2.10`; the lock moves substrax from 0.1.11 and
  nothing else (pydantic was already locked through the optional extras). Calibrax's `setup.sh`
  writes its managed environment file with `python -m substrax.runtime.managed_env` (substrax
  0.1.12), records are typed with `substrax.typing.JsonValue` (0.1.13) and read with
  `substrax.records.read_record` (0.1.14).
- Every record's `from_dict` takes `Mapping[str, JsonValue]` and reads through `read_record`:
  each field is checked against its annotation, and a malformed record raises
  `pydantic.ValidationError` naming each field's path, where a string in a number field or a
  number in a string field was stored as given. JSON integers in float fields read as floats.
  `to_dict` returns `dict[str, JsonValue]`. A stored `Run` must carry `id` and `timestamp`, and a
  stored `BenchmarkResult` its `timestamp`; the old reader dated a `BenchmarkResult` without one at
  0.0. Every file `to_dict` writes reads as before: all 86 stored runs and results in datarax and
  cellifex read to the same values.
- `calibrax.core` loads each export on first use (scientific-python SPEC 1 through
  `lazy-loader>=0.5`, from the package's `__init__.pyi`, which type checkers read), so
  `calibrax.core.models`, `calibrax.core.registry`, `calibrax.core.record_values`,
  `calibrax.storage`, `calibrax.ci`, `calibrax.analysis` and `calibrax.validation` import without
  JAX or Flax; importing any of them loaded both through the package's adapters and protocols.
- `calibrax.profiling` loads each export on first use the same way, and `TimingSample` and
  `CallTiming` live in `calibrax.profiling.timing_records`, so `BenchmarkResult`
  (`calibrax.core.result`) and the resource, energy and timing records import without JAX or
  Flax; each loaded both, about 0.6 s, through the package's eager imports. Every name
  `calibrax.profiling` exported still imports from it.
- `calibrax.profiling.flops.cost_mapping(cost)` narrows what `jax.stages.Lowered.cost_analysis()`
  returns, which jax types `Any` and documents as arbitrary (a mapping, a list holding one, or
  `None`), to its numeric fields; `FlopsCounter` reads the analysis through it, and
  `FlopsCounter.count(fn, *args)` is typed with `substrax.typing.PyTree`.
- The `cuda12` extra depends on NVIDIA's `nvidia-ml-py>=12.0.0`, which provides the `pynvml`
  module, in place of the `pynvml` distribution, which is deprecated in its favour and warned
  on every import. `MemoryOptimizer.analyze_pipeline_memory` is generic in the sample type.
- GPU readings are typed: `GPUProfilerProtocol` is `memory() -> GpuMemory | None`,
  `utilization() -> float | None`, `clocks() -> GpuClocks | None` and
  `power() -> GpuPower | None`, in place of `get_utilization`, `get_memory_usage`,
  `get_clock_info` and `get_power_info` returning dictionaries; a reading the source cannot take
  is `None`, and an error is raised. `ResourceMonitor` and `AdvancedMonitor` read the protocol
  as typed.
- NVML is the integration module `calibrax.profiling.nvml`: `NvmlDevice(index)` initialises NVML
  once, is a context manager, reads memory, compute utilization, clocks and power, and returns
  `None` only for a reading NVML reports unsupported on that GPU. `GPUMemoryProfiler(device=None)`
  reads memory from JAX's device statistics and nothing else; `has_gpu`, `PYNVML_AVAILABLE` and
  the NVML methods are gone, and `analyze_memory_pattern(readings)` is a
  module function over `GpuMemory` readings.
- `EnergyMonitor(sample_interval_sec, *, gpu=None)` measures the GPU through the power source it
  is given (`GpuPowerSource`, which `NvmlDevice` satisfies) and the CPU only without one; it
  read NVML GPU 0 itself, starting NVML on every sample. GPU energy is a running integral,
  where every sample re-summed all earlier readings.
- The CLI loads each command's module when the command runs (click's lazily loaded
  subcommands), so `calibrax --help` and the store commands do not load JAX, and `export`
  without the `wandb` extra fails with the integration module's install command. `profile
  --energy` measures CPU energy; GPU energy is the new `profile-gpu --gpu-index N`, which reads
  the GPU through `NvmlDevice` and needs the `cuda12` extra. `profile` waits on each result
  with `jax.block_until_ready`, which covers every array in a nested result, where the CLI's
  own sync reached only the first level of a tuple or list. `export --project` is a required
  option.
- No module imports inside a function: the metric registrations, the image, geometric and
  generative metrics and the CLI import at the top, and ruff's `PLC0415` is enforced; an
  import-linter contract (`acyclic_siblings`) keeps the package free of import cycles.
- An error inside `ResourceMonitor`'s or `EnergyMonitor`'s sampling thread is raised when the
  monitor exits; it ended the thread with a traceback on stderr, and the summary covered the
  samples taken before it as if the run had been complete.
- Hardware specs are `HardwareSpec` records (`name`, `peak_flops`, `memory_bandwidth`,
  `tensor_core_shapes`, `simd_width`, and the derived `critical_intensity`) in place of
  dictionaries; `peak_flops_bf16`, which repeated `peak_flops`, is gone. `HARDWARE_SPECS` names
  each chip precisely, with vendor figures cited in the module: `a100_sxm4_40gb`,
  `a100_pcie_40gb`, `a100_sxm4_80gb` (was `a100_80g`), `a100_pcie_80gb`, `h100_sxm` (was `h100`,
  now 989.4 TFLOPS), `h100_pcie`, `rtx_4090`, `tpu_v4`, `tpu_v5e`, `tpu_v5p`, `tpu_v6e` and
  `cpu_generic`. `detect_hardware_specs()` names the chip by the `device_kind` JAX reports
  (`spec_for_device_kind`) and returns `None` for one the table lacks.
- `RooflineAnalyzer(hardware_specs=...)` takes a `HardwareSpec` or `None`; analysing with `None`
  raises `UnknownHardwareError`. FLOPs come from `FlopsCounter`, and a function XLA cannot cost
  raises `FlopsUnavailableError`; memory traffic is the inputs' bytes plus every output leaf's
  bytes from `jax.eval_shape`. A `flops_override` of 0 is used as given.
- `BenchmarkAdapter[TargetT]` is generic in its target (`target` returns `TargetT`), and an
  adapter a registry holds declares `can_adapt(target) -> TypeIs[TargetT]` (PEP 742), as
  `NNXBenchmarkAdapter` does for `nnx.Module`: `AdapterRegistry.register` and `register_adapter`
  take such a class (`AdapterClass[TargetT]`), and `adapt(target: object)` returns an `Adapter`
  (`BenchmarkAdapter[object] | NNXBenchmarkAdapter`), where every one of them was `Any`. Requires
  `typing_extensions>=4.10`, the release that added `TypeIs`.
- Plots live in `calibrax.exporters.plots`, the matplotlib integration: `PlotGenerator(output_dir)`
  with `comparison_plot`, `scaling_plot`, `convergence_plot` and `metric_values_plot`, each
  returning the written path and refusing empty input with `ValueError`. Importing the module
  without matplotlib raises `ImportError` naming the `publication` extra. `PublicationGenerator`
  writes tables only; its plot methods, which returned `None` with a logged warning when
  matplotlib was missing and `None` for empty input, are gone. Stateful metrics no longer carry
  `.plot()`; plot a metric's values with
  `PlotGenerator(dir).metric_values_plot(metric.compute(), title=metric.name, filename=metric.name)`.
- `calibrax.exporters.wandb` and `calibrax.exporters.mlflow` are the wandb and MLflow
  integrations: each imports its library at the top, and importing it without the library
  raises `ImportError` naming the extra. `WANDB_AVAILABLE` and `MLFLOW_AVAILABLE` are gone, with
  the constructors' checks. `WandBExporter.log_figures(figures)`, which wrapped whatever it was
  given in `wandb.Image`, is `log_images(images: Mapping[str, wandb.Image])`: log a matplotlib
  figure as `wandb.Image(figure)`. Regression alerts go to the run they belong to
  (`Run.alert`), `export_trends` takes any `TrendSource` (a `Store` is one), and table cells are
  typed. MLflow's run summary is written to a temporary directory that is removed with it.
- `calibrax.profiling.carbon` is the codecarbon integration: it imports codecarbon at the top
  and raises `ImportError` naming the `codecarbon` extra without it; `CODECARBON_AVAILABLE` and
  the constructor's check are gone.
- `calibrax.analysis.changepoint` is the ruptures integration: it imports ruptures at the top
  and raises `ImportError` naming the `changepoint` extra without it; `RUPTURES_AVAILABLE` and
  the check inside `detect_change_points` are gone.
- SciPy is a declared dependency (`scipy>=1.15`, the floor JAX itself requires) and the `stats`
  extra is gone: JAX always installs SciPy, so the extra added nothing and the significance
  tests' "SciPy missing" paths could not run. `paired_significance_test` loses its pure-Python
  sign-test fallback, which reported its result as `method="wilcoxon"`. The dev extra adds
  `scipy-stubs`, SciPy's type stubs, so the tests' results are typed.
- Monitoring reports are typed: `AdvancedMonitor.get_monitoring_summary()` returns a
  `MonitoringSummary` (`thresholds`, `alert_count`, `metric_history` of `MetricHistorySummary`,
  `is_monitoring`) and `ProductionMonitor.get_pipeline_health_report()` a
  `PipelineHealthReport` (`pipelines` of `PipelineStats`, `overall_health`, `baselines`,
  `total_executions`), with health levels as `PipelineHealth`; read them by attribute where
  they were dicts. `ProductionMonitor` takes `AdvancedMonitor`'s three keyword arguments
  instead of `**kwargs`, and `ProductionMonitor.executions` returns the recorded
  `PipelineExecution`s with their metadata, which nothing could read before.
- `Run.environment`, `Run.metadata`, `BenchmarkResult.metadata` and `BenchmarkResult.config` are
  `calibrax.core.record_values.Metadata`: JSON values and the JAX or NumPy scalars a computation
  produces (`MetadataValue`), written as Python numbers by `to_dict`, in place of
  `dict[str, Any]`. A consumer reading a structured value from them narrows it.
- `sliced_wasserstein` computes `SW_p = (mean over directions of W_p^p)^(1/p)` (Bonneel et al.
  2015; Nadjahi et al. 2020, eq. 5; POT). It returned the mean of the per-direction `W_p`, which
  for `p > 1` is lower: 0.341 against 0.379 on a 10-dimensional Gaussian pair. `key` is
  required, as a key or an `nnx.Rngs` (its `sample` or `default` stream), through
  `substrax.rng.key_from`; the
  silent `PRNGKey(42)` default is gone. `num_projections` defaults to 256
  (`SLICED_WASSERSTEIN_PROJECTIONS`), unequal sample counts raise `ValueError`, and the gradient
  at identical samples is finite.
- The registry's `sliced_wasserstein` entry is `registry_sliced_wasserstein`, which fixes the
  directions with `SLICED_WASSERSTEIN_REGISTRY_SEED` so suite runs compare like with like, and is
  marked `is_true_metric=False`: over a fixed set of directions the value is a pseudometric.
- `rmse` takes the keyword-only `mask`, `weights`, `reduction` and `axis` of `mse`: the root of
  the (masked, weighted) mean over `axis`, then `reduction` over the remaining roots (`"none"`,
  `"mean"`, `"sum"`; `"batch_sum"` raises). Its gradient at a perfect prediction is 0 where it
  was NaN, through the new `safe_root` helper, which `sliced_wasserstein` shares.
- Distances built on a root have a finite gradient at a perfect match, where it was NaN:
  `euclidean_distance`, `mahalanobis_distance`, `minkowski_distance`, `hellinger_distance`,
  `mmd`, `rmsd`, `spectral_distance`, `graph_edit_distance_approx`,
  `spd_log_euclidean_distance`, `stiefel_distance`, `relative_error` and `relative_l2_error`.
  `energy_score`'s gradient was NaN for every ensemble, because each member's distance to
  itself entered the spread term through `jnp.linalg.norm`; it is finite. They take their roots
  through `safe_root` and the new `safe_norm` (the JAX FAQ's inner-and-outer `where`, with
  derivative 0 at 0 as in `optax.safe_norm`); values are unchanged.
- `randers_distance(a, b, *, direction, magnitude)` replaces `drift=`: the drift is
  `magnitude * direction / ||direction||`, `magnitude` is a Python float checked to lie in
  `[0, 1)` (`TypeError` for an array, `ValueError` outside the range), and the direction may be
  traced. The old check read `float(norm(drift))`, which cannot run inside `jax.jit`; the
  magnitude-and-direction form follows Finsler MDS (Dages et al. 2025). Pass the old `drift` as
  `direction=drift, magnitude=float(jnp.linalg.norm(drift))`.
- The functional metrics are typed with `jax.typing.ArrayLike` for array inputs and `jax.Array`
  for array outputs, JAX's recommendation for public APIs, in place of `Any`; private helpers
  that receive converted arrays take `jax.Array`. pyright strict checks them.
- `MetricFn`, a metric function returning a `jax.Array`, types the registry, composition,
  wrappers and fairness helpers; they declared `Callable[..., float]` although every metric
  returns an array; it admits a Python float for the host-side text metrics. `MetricValues` types
  `calculate_all`'s result.
- `MetricLearningLoss.__call__(embeddings, labels)` takes array-likes and no `**kwargs`: every
  loss ignored them (`ContrastiveLoss`, `TripletMarginLoss`, `NTXentLoss`), so they were a
  suppressed unused argument, not an interface.
- `coverage(items, *, catalog_size)` drops the unused `relevance` argument, counts distinct items
  with a fixed-length `jnp.bincount`, so it runs under `jax.jit` (`catalog_size` static) and
  `jax.vmap` where `jnp.unique` could not, and ignores ids outside `[0, catalog_size)`; a negative
  id had counted as item 0. Its registry entry is `MetricSignature.CUSTOM`, since a suite cannot
  call it as `fn(predictions, targets)`.
- `BenchmarkAdapter` is an abstract base class with an abstract `can_adapt`, as the architecture
  notes describe it; the base returned `False` for every target, so an adapter that did not
  override it could never be selected by `AdapterRegistry`. Adapters implement `can_adapt`.
- `LearnedMetric.__init__(name)` no longer takes `rngs`, which it ignored; a subclass creates its
  layers with its own `nnx.Rngs` (`LPIPSMetric` and the user-guide example updated).
- `BootstrapMetric` and `StatisticalAnalyzer` compute through `bootstrap_interval`; they were two
  host-side loops with their own interval rules and fixed default seeds (0 and 42).
  `BootstrapMetric(metric, num_resamples=, confidence=).compute(predictions, targets, *, key)`
  returns a `BootstrapInterval` instead of a dict, and `num_bootstraps` and `seed` are gone.
  `StatisticalAnalyzer(*, key, bootstrap_resamples=)` takes a key in place of `seed` and splits it
  on each call, so successive calls draw fresh resamples and the same key reproduces them.
- `ThresholdMetric.evaluate` returns a `ThresholdResult` (`value`, `passed`, `threshold`,
  `metric_name`) instead of a dict. The composition classes and wrappers type their arrays as
  `ArrayLike`, and a metric collection's pass-through keywords as `object`.
- `FrozenBackboneMetric[FeaturesT]` is generic in the features its `_extract_features` returns
  and `_accumulate` receives (`FIDMetric` and `BERTScoreMetric` use `dict[str, jax.Array]`,
  `InceptionScoreMetric` `jax.Array`); `update` takes array keywords. `DatasetProtocol[ItemT]` and
  `BatchableDatasetProtocol[ItemT]` are generic in their items, and the batchable protocol extends
  the plain one; `get_batch` returns `dict[str, jax.Array]` and `MetricProtocol.compute`
  `jax.Array | float`. `LPIPSMetric.update(*, features_a, features_b)` names its per-layer feature
  sequences instead of reading them from `**kwargs`. The scientific plugin functions take
  array-likes and return arrays.
- `time_calls(call, *, warmup, iterations, percentiles, sync)` times a zero-argument callable:
  close over the inputs (`lambda: step(state, batch)`). It took `func, *args, **kwargs` beside its
  own keyword options, so a function with a `warmup`, `iterations`, `percentiles` or `sync` keyword
  could not be timed. `TimingCollector.measure_iteration` is generic in the batch type, and results
  handed to a sync function are `substrax.typing.PyTree`.
- `CompilationProfiler.profile_jit_compilation` keeps the wrapped function's signature
  (`Callable[P, R]`) and gives each wrapper its own compiled functions. The profiler keyed its
  one cache on the function's name, so two functions named alike (two lambdas) with matching
  input shapes shared a compiled function and the second returned the first's result. Results
  are waited for with `jax.block_until_ready`, through nested pytrees; `reset()` makes each
  wrapper compile again. The unread shape, dtype and timestamp records are gone.

### Fixed

- `mmd` is Gretton et al.'s (2012) `MMD_b`, the kernel distance between the samples' mean
  embeddings (eq. 5), non-negative by construction. It took the root of the unbiased `MMD^2`
  estimate clamped at 0, which is neither: the clamp biases it upward and the root of an
  unbiased `MMD^2` estimate is not an `MMD` estimate. An unknown `kernel` raises `ValueError`;
  any name but `"rbf"` selected the Laplace kernel.
- `grassmann_distance` takes the principal angles from both their cosines and their sines, as
  Knyazev and Argentati (2002) and `scipy.linalg.subspace_angles` do: it read 3.45e-4
  between a subspace and itself, returned 0.0 for an angle of 1.2e-4 (float32 `arccos` near
  1), and had a NaN gradient at identical subspaces, which is now finite.
- `sinkhorn_divergence` is the debiased Sinkhorn divergence of Feydy et al. (2019) on the
  entropic transport objective, computed in the log domain, and differentiable: its
  `lax.while_loop` could not be reverse-differentiated although it was registered as
  differentiable, `exp(-C / eps)` underflowed for costs well above `eps`, and it returned the
  unregularised transport cost of the entropic plan. It matches OTT-JAX 0.6.0 to 5e-7 in
  value and 2e-6 in gradient; gradients come from the dual potentials, so memory does not
  grow with the iterations. `max_iter` defaults to 1000 and `threshold` (1e-4) bounds the
  marginal's L1 error.
- `vendi_score` has a finite gradient for a rank-deficient similarity matrix (more samples
  than feature dimensions): the entropy's `log` was guarded outside only, so the zero
  eigenvalues gave 0 * inf = NaN.
- Clustering and fairness metrics read labels as names. `jnp.unique(labels, size=max + 1)` padded
  the missing ids with the smallest label, so clusters labelled `{0, 2}` or `{1, 2}` counted
  one cluster twice: silhouette 0.33 for a 0.99 clustering, and ARI, NMI, AMI, V-measure,
  Calinski-Harabasz and Davies-Bouldin all changed with the label values. Every one now
  matches scikit-learn under any naming, with scikit-learn's edge-case conventions (a
  singleton cluster's silhouette is 0) and exact zero self-distances.
- `adjusted_mutual_information` uses the exact expected mutual information of Vinh, Epps and
  Bailey (2010, eq. 24) in place of the approximation `(R - 1)(C - 1) / 2N`, and normalises by
  the arithmetic mean of the entropies by default (`average=` as scikit-learn); it matches
  scikit-learn to float32 resolution up to 20000 samples. `v_measure(beta=...)` is Rosenberg
  and Hirschberg's `(1 + beta) h c / (beta h + c)`; it squared `beta`.
- `balanced_accuracy` averages recall over the classes the targets hold, as scikit-learn does;
  a predicted class no target has counted as a recall of 0.
- `ProductionMonitor` kept every execution, so its memory grew without bound in a long-running
  process: the health report's statistics are now running tallies over every execution
  (count, success rate, mean, min and max stay exact), `executions` holds the most recent
  `history_maxlen`, and `AdvancedMonitor(history_maxlen=...)` sets the bound for the metric
  histories too (100 by default, as before). The error-rate alert reads each pipeline's own
  last 20 executions; it read that pipeline's runs among the last 20 of all pipelines, so a
  pipeline run rarely beside a busy one never reached the three it needs and never alerted.
- A new `Run` is stamped with `datetime.now(UTC)`, and `Run`, `TrendPoint` and `ChangePoint`
  timestamps are always aware (`calibrax.core.record_values.aware`). `Run` defaulted to naive
  local time while other writers stored aware times, so `Store.latest()`, `list_runs()` and
  trend extraction raised `TypeError` on a store holding both. A stored naive timestamp, which
  `datetime.now()` wrote as local time, reads as local time converted to aware: the same
  instant on the machine that wrote it. `to_dict` now writes an offset (`+00:00` for new
  runs).
- `CarbonTracker(country_iso_code=...)` uses codecarbon's `OfflineEmissionsTracker`, the tracker
  that takes a country. `EmissionsTracker` refuses `country_iso_code` with `TypeError`, and the
  fallback that caught it retried without the country, so the requested country was dropped
  without a warning and the machine's detected location was used instead.
- `detect_change_points(method="window")` reports each `ChangePoint.index` as a Python `int`; ruptures'
  `Window` returns NumPy integers, which the record stored as given. ruptures is typed through a
  local stub (`typings/ruptures`), since it ships no type information, and imported where used.
- `GPUMemoryProfiler.get_utilization()` reported memory occupancy (bytes in use over the limit)
  as GPU utilization; `NvmlDevice.utilization()` reports NVML's compute utilization, and
  `GPUMemoryProfiler.utilization()` is `None`, since JAX does not report it.
- A wrapped RAPL counter added only its new reading to the CPU energy, dropping the energy used
  up to the wrap; the increase is now measured across the counter's range
  (`max_energy_range_uj`), and without a readable range CPU energy is `None` rather than an
  undercount.
- `detect_hardware_specs()` reported every GPU as an A100 80GB and every TPU as a v5e, so roofline
  utilisation on any other chip was computed against another chip's peak and bandwidth (an
  RTX 4090 against 312 TFLOPS and 2,039 GB/s, where it has 165.2 TFLOPS and 1,008 GB/s), and it
  gave Apple's Metal backend the CPU figures.
- `RooflineAnalyzer` invented figures when it could not measure them: ten FLOPs per input
  element when XLA's cost analysis was unavailable, and twice the input bytes as memory
  traffic when running the function eagerly failed; it also counted only tuple, list or single
  array outputs.
- `analyze_complexity` counts parameter memory from each parameter's dtype. It assumed four bytes
  per parameter, so a bfloat16 model's parameter memory read twice its size and a float64 model's
  half; parameter counts and the operation estimate use exact Python integers, where a product
  of an input shape computed as an int32 array could overflow.

### Removed

- `MetricEntry.required_extra` and `register_metric(required_extra=...)`: no metric set it and
  nothing read it; an optional dependency is its integration module's import.
- `HARDWARE_SPECS["cpu_generic"]` (2 TFLOP/s, 200 GB/s), a stand-in that was not a
  measurement, and its `"cpu"` device-kind entry: `detect_hardware_specs()` returns `None` on
  the CPU backend, and `RooflineAnalyzer` raises `UnknownHardwareError` there until it is
  given a spec, `measure_hardware_spec(dtype=...)` for one. Measured on an i7-13700, XLA reaches
  32-34 GB/s and a ridge point of 36-44 FLOPs/byte, where the stand-in gave 200 GB/s and 10.
- `calibrax.profiling.gpu.AdaptiveOperation` and `HardwareConfig`. Their critical batch sizes
  (298, 240, 128, 32) and tile sizes were copied from a guide without a source, the H100's
  298 is the scaling book's 295 miscopied, and every GPU but an A100 or H100 was "legacy
  float32". What they reported that can be measured is in `HardwareSpec`: the ridge point
  `critical_intensity` (the scaling book's critical batch size) and `tensor_core_shapes`.
- `scripts/setup_env.py`. `setup.sh` runs `python -m substrax.runtime.managed_env write --prefix
  CALIBRAX`, which writes the memory fraction as `XLA_CLIENT_MEM_FRACTION` and always unsets the
  deprecated `XLA_PYTHON_CLIENT_MEM_FRACTION` (jaxlib refuses both at once); inspect the layering
  with `python -m substrax.runtime.managed_env show --prefix CALIBRAX --env-file .calibrax.env
  --user-env .env --user-env .env.local`. A user-owned `.env` that still exports the deprecated
  name overrides the managed file and stops JAX's CUDA backend from starting.

### Security

- The lock takes the fixed releases of eight transitive packages that pip-audit reports for the
  `dev` and `test` environments: gitpython 3.1.62, jwcrypto 1.6.1, mako 1.4.1, pillow 12.3.0,
  pyasn1 0.6.4, sqlparse 0.6.0, and starlette 1.6.0 with fastapi 0.141.1 (fastapi 0.129.0 capped
  starlette below its fixes). No other locked version moves.
- `BisectionEngine.bisect` resolves `good_commit` and `bad_commit` to commit hashes with
  `git rev-parse --verify --end-of-options <ref>^{commit}` before any other git command, and
  refuses a ref that names no commit with `ValueError`. Refs were placed in git's argument list
  as given, so one beginning with `-` was parsed as an option. Branch names and tags keep
  working, the culprit is reported as a full hash, and a range starting at the root commit,
  which failed on `root^`, bisects.
- `vmaf_score` escapes its libvmaf options at both levels FFmpeg's filtergraph syntax defines, so a
  `model` string holding `:`, `,`, `;` or brackets stays one option value instead of adding options
  or filters; it passes inputs as absolute `file:` URLs, so a name holding `:` is not read as
  another protocol; and it resolves `ffmpeg` with `shutil.which`, raising `RuntimeError` when it
  is missing.
- The lock moves anyio from 4.12.1 to 4.14.2 for CVE-2026-63374 and CVE-2026-64847; nothing else moves. 4.14.2 is the first fixed release; 4.15.1 needs typing-extensions 4.16.0, which a single-package upgrade does not allow to move.

## [0.1.9] - 2026-09-18

### Changed

- Requires `substrax>=0.1.11`; the lock moves it from 0.1.9. Calibrax uses substrax's device
  detection only, which 0.1.10 and 0.1.11 leave as it was; 0.1.11 caps jax below 0.11.2, whose
  renamed `jax.experimental.hijax.HiPrimitive` flax 0.12.9 imports at module load, and a
  resolver given `substrax>=0.1.10` keeps jax 0.11.2 and picks 0.1.10 instead, so a fresh
  install of calibrax resolved the failing pair until the floor moved. The build-verification
  smoke installs the wheel with `--refresh` and imports `calibrax.core.adapters`, which loads
  the stack; `import calibrax` alone never did.

### Security

- The lock moves cryptography from 49.0.0 to 50.0.1 for GHSA-g6cj-pr64-35w5. mlflow 3.15.2
  required cryptography below 50, so mlflow (the `mlflow` extra, with its skinny and tracing
  wheels) moves to 3.16.1, which also leaves the affected range of GHSA-h7x2-h6g9-p789 (the
  AI gateway's `api_base` flaw, affected through 3.15.2). The exporter calls the tracking
  client only (`start_run`, `set_tracking_uri`, `set_experiment`, `log_metric`, `log_params`,
  `log_param`, `log_artifact`), which 3.16 leaves as it was; its breaking changes are the
  server's basic-auth default, pyspark below 3.4.4 and the gateway's static prefix.

## [0.1.8] - 2026-09-17

### Added

- `reduce_values(values, *, mask, weights, reduction, axis)` is public, from `calibrax.metrics`
  and `calibrax.metrics.functional`: the reduction every calibrax loss uses (a mask excludes
  elements, weights give the weighted mean, an empty selection is `0.0`, `"none"`, `"mean"`,
  `"sum"` and `"batch_sum"`), so a consumer reduces its own element-wise losses the same way
  instead of keeping a reducer of its own.

## [0.1.7] - 2026-09-17

### Added

- `charbonnier_loss`, the differentiable L1 ``(e^2 + eps^2)^(alpha / 2)``, registered as a
  regression loss; artifex's copy retires onto it.
- `softmax_cross_entropy(logits, labels)`, the cross-entropy of integer labels under the softmax
  of `logits` with the class axis last, registered under the classification domain with the
  `CUSTOM` signature; DiffBio's `cross_entropy_loss` retires onto it.
- Every loss (`mse`, `mae`, `huber_loss`, `charbonnier_loss`, `relative_l2_error`,
  `softmax_cross_entropy`) takes keyword-only `mask`, `weights`, `reduction` (`"none"`, `"mean"`,
  `"sum"`, `"batch_sum"`) and `axis`, reduced by one shared function: a mask excludes elements
  from sums and means, weights give the weighted mean `sum(w x) / sum(w)`, and a mean over no
  element (an all-false mask, weights summing to zero) is `0.0`, one documented finite result a
  caller can check at the host boundary. jit and grad work through the mask.

### Changed

- `time_calls(func, *args, warmup=3, iterations=10, percentiles=(50, 90, 99), sync=..., **kwargs)`
  times a callable and reports the median and percentiles of its timed calls (`CallTiming`),
  with `jax.block_until_ready` over the whole result pytree as the default sync; pass
  `jax.jit(f)` to time the compiled program. `RooflineAnalyzer` measures through it and reports
  the median. `TimingCollector` built without `sync_fn` now waits for each batch result with
  `jax.block_until_ready` where it waited for nothing, so timings it records are not comparable
  with baselines recorded before this release; `TimingSample.to_dict` keeps its fields, which
  the JSON run store persists.
- pytest measures coverage by source directory, `--cov=src/calibrax` in addopts and in the CI
  test command; a package name matched executed code by module, so a package file run as a
  script reported 0%. `tests/ci/test_ci_coverage.py` fails on a `--cov` that is not a directory.
- Requires `substrax>=0.1.9`, the latest release; the lock moves from 0.1.0.
- `fbeta_score` and `f1_score` with `average="macro"` or `"weighted"` return the mean (or
  support-weighted mean) of the per-class F-beta, as scikit-learn and torchmetrics define it. They
  returned the F-beta of the averaged precision and recall, which is not the same number, so
  published macro and weighted F scores change. `precision`, `recall`, `fbeta_score` and
  `f1_score` take `num_classes`; passed statically it makes the per-class averages jit-compatible.
- `MetricCollection.from_registry` admits only metrics with the `PREDICTIONS_TARGETS` signature,
  because `compute_functional` calls every member with that pair; `crps` (ensemble signature)
  no longer joins a `general` collection that would have called it with plain predictions.

### Removed

- `calibrax.profiling.measure_execution_time`; `time_calls` replaces it and reports the median
  rather than a mean, which one slow call moves.

## [0.1.6] - 2026-09-11

### Changed

- The README names calibrax's one Avitai dependency, substrax, instead of saying it depends on
  none of the others, and no longer claims configurable severity levels for regression
  detection, which compares each metric against a threshold.
- `scripts/derive_status.py` checks every documented copy of the Tier 0 metric count and domain
  count across the README and the documentation, the README's domain list, and the per-domain
  table in the metrics overview, and fails when a listed document drops its claim. The copies
  that had drifted are corrected: `docs/contributing/index.md` said 17 domains, the README's
  domain list named `regression` and omitted `general`, `forecasting`, `uncertainty` and
  `generative`, and the metrics-overview table summed to 131 rather than 137.

### Fixed

- `FIDMetric` took the square root of the eigenvalues of the plain product of the two
  covariance matrices. That product is not symmetric, so the trace term was wrong whenever
  the covariances did not commute: between 2.8% and 21.7% high on 4- to 64-dimensional
  features and 49.5% high on 2048-dimensional Inception features. The plugin now computes
  through `generative.frechet_feature_distance`, and `InceptionScoreMetric` through
  `generative.inception_score` with a single split, so each score has one implementation.
- `BERTScoreMetric` reported F1 of the averaged precision and recall. It now averages
  per-pair F1, as the reference BERTScore does; the two differ whenever pairs differ.
- `generative.frechet_feature_distance` returned NaN when a side had one sample. It raises
  `ValueError`, and so does `FIDMetric.compute()` with fewer than two accumulated samples.
- `generative.frechet_feature_distance` lost precision on correlated features, and its result
  depended on the LAPACK build.
  - **Cause.** It formed both covariance matrices in float32 and took eigendecomposition
    square roots of one covariance and of the product `S_r^{1/2} S_g S_r^{1/2}`. Forming a
    covariance from a feature matrix squares that matrix's condition number, and correlated
    features give covariances with condition numbers up to about 5e7. Their smallest
    eigenvalues then sit below float32 resolution, so the square roots of those eigenvalues are
    rounding noise. On such features the result moved by up to 4.3e-4 relative under
    float32-scale input noise, and by up to 4.7e-5 between LAPACK's symmetric eigensolvers.
    The new equivalence test passed on Linux (4.3e-7 off) and failed on both macOS lanes
    (1.3e-4 off). Near-rank-deficient features, and fewer samples than features, were up to
    5.4e-4 off on every platform.
  - **Identity.** The cross term equals the trace norm of `S_r^{1/2} S_g^{1/2}`, the sum of its
    singular values: `tr (S_r^{1/2} S_g S_r^{1/2})^{1/2} = ||S_r^{1/2} S_g^{1/2}||_*`
    (Bhatia, Jain and Lim, "On the Bures-Wasserstein distance between positive definite
    matrices", Expositiones Mathematicae, 2019, arXiv:1712.01504, Remark 1). Mathiasen and
    Hvilshøj, "Fast Fréchet Inception Distance" (arXiv:2009.14075), compute this term from the
    centred feature matrices instead of the covariances. In 32-bit precision they report errors
    at least 1000 times smaller than `scipy.linalg.sqrtm`.
  - **Computation.** Each centred feature matrix is factored with a thin QR, `X - mean = Q R`.
    Since `X_r X_g^T = Q_r (R_r R_g^T) Q_g^T` and each `Q` has orthonormal columns, the cross
    term is the sum of the singular values of `R_r R_g^T` divided by `sqrt((n_r - 1)(n_g - 1))`,
    and `tr S = ||R||_F^2 / (n - 1)`. No covariance is formed. This differs from Fast FID in two
    ways, neither taken from a published method.
    - The QR keeps the matrix at most d x d, whatever the sample count.
    - Singular values are taken directly, rather than eigenvalues of the Gram matrix
      `(C_r^T C_g)(C_g^T C_r)`, which would square the condition number again. This is the same
      reason least-squares solvers prefer QR to the normal equations.
  - **Evidence and its limits.** The float64 reference is SciPy's `sqrtm`, cross-checked
    against the float64 identity.
    - The new form stayed within 1.2e-6 relative of that reference on synthetic Gaussian
      features of 16 to 2048 dimensions, including near-rank-deficient features and fewer
      samples than features.
    - It moved by at most 1e-6 under the same input noise, and between LAPACK's SVD drivers.
    - These measurements used CPU LAPACK on Linux. Real Inception features and GPU backends
      were not measured separately.
    - `generative.frechet_distance`, which receives covariances rather than features, keeps
      the eigendecomposition form and its float32 limit.

## [0.1.5] - 2026-09-09

### Added

- `text.perplexity` takes a `mask` so padding and prompt positions stay out of the mean;
  a mask that keeps nothing scores as infinite perplexity. Language-model evaluations in
  artifex score masked token log-probabilities through it instead of carrying their own
  masked mean.

## [0.1.4] - 2026-09-09

### Added

- `generative.frechet_distance` (from Gaussian statistics) and `frechet_feature_distance`
  (from feature matrices), the core of the Fréchet Inception Distance on the
  eigendecomposition square root; `generative.inception_score` with
  `inception_score_per_split` for its error bar; `statistical.correlation_preservation`
  for synthetic-data fidelity, `statistical.autocorrelation` for sequence batches and
  `statistical.skewness`; `geometric.rmsd` over the atoms two masked conformations share and
  `geometric.pairwise_rmsd`. Moved from artifex's evaluation helpers with their behaviour
  pinned by tests, so artifex's metric classes can wrap calibrax instead of carrying copies.
  Five of them register as Tier 0 metrics.

## [0.1.3] - 2026-09-09

### Added

- Three metric domains, moved from the sibling packages with their tests and given
  the Tier 0 conventions (positional inputs, scalar means, static shape checks):
  `forecasting` (fair CRPS, energy score, rank and PIT histograms, spread-skill ratio,
  ranked probability score with its ensemble and skill-score forms, event
  reliability; from opifex), `uncertainty` (PICP, MPIW, interval and Winkler score,
  Gaussian NLL, regression calibration error, predictive entropy, ensemble mutual
  information, ANEES, non-credibility index, chi-squared credibility interval; from
  opifex) and `generative` (k-NN manifold precision and recall, density-weighted
  variants, distance to closest record, memorization rate; from artifex).
  `relative_l2_error` and `per_sample_relative_l2` join the general domain (from
  opifex) and `kolmogorov_smirnov_distance` the divergence domain (from artifex);
  `matrix_sqrtm` is a shared helper. The registry holds 132 Tier 0 metrics across
  20 domains.

### Fixed

- `HARDWARE_SPECS["tpu_v5e"]` carried a 1.6 TB/s memory bandwidth, the TPU v6e figure;
  the v5e chip has 819 GB/s, so its ridge point is 240 FLOPs/byte rather than 123 and
  the roofline classified memory-bound work on v5e as compute-bound. Each entry's
  `critical_intensity` is now derived from its two published figures instead of typed
  beside them, and the tests pin the figures to the vendor specifications.

### Changed

- Depends on `substrax>=0.1.0`. Hardware identity (`detect_hardware_specs`, the
  adaptive-operation platform choice) is read from `substrax.devices.detect_devices()`
  rather than from `jax.default_backend()` and `jax.devices()` directly; the spec table
  and the returned dictionary shape are unchanged.
- **Floors match what is tested.** `jax>=0.11.1`, `jaxlib>=0.11.1` and `flax>=0.12.9` are
  the versions every release since 0.1.2 has resolved and run CI against; the previous
  `>=0.4.0` and `>=0.12.1` floors promised compatibility nothing checked. `numpy` is
  `>=2.1` (jax's own floor) with no ceiling: the `<2.5.0` cap was a snapshot from a
  dependency refresh with no recorded reason, and the lock now resolves numpy 2.5.
- CI checks that `uv.lock` is current, runs the tests on Python 3.13 as well as 3.12,
  uploads coverage from the 3.12 lane (the old condition named 3.11 and never fired),
  checks distributions with `twine check --strict`, and installs bandit and pip-audit
  from the `dev` extra with bandit blocking at medium severity. Pre-commit gains
  import-linter (the layering `cli > ci, metrics > exporters, monitoring > analysis,
  statistics, storage, validation > core > profiling`), interrogate and
  validate-pyproject; the standalone pydocstyle hook is replaced by ruff's docstring
  rules under the Google convention. Pyright runs in `standard` mode on `src/`.
- Lint now enforces the annotation, argument, bugbear, comprehension, complexity, docstring,
  naming, pylint, pytest-style, pathlib, return, security, simplification, print and
  try-except rule families (the same set as substrax), with the reasons for every ignored
  rule recorded in `pyproject.toml`. The code changes it required: every threshold in the
  profiling, monitoring, fairness and analysis modules is a named module constant;
  `BisectionEngine` resolves `git` through `shutil.which` and fails fast when it is
  missing; `zip` calls over paired sequences are strict; `BenchmarkAdapter` is a plain
  base class (it never declared an abstract method); `Store.ingest` lost its unused
  `format` parameter.

### Fixed

- `FlopsCounter` counted 0 FLOPs for anything inside a nested `jax.jit`, a
  `jax.checkpoint` or a custom-derivative call such as `jax.nn.relu`, and skipped
  `lax.cond` branches: its hand-maintained primitive table had not followed jax's
  primitive names (`pjit` became `jit` in jax 0.7). It now reads XLA's cost analysis
  of the function's lowering, the estimate `flax.nnx.tabulate` reports, so nested
  computations count and the table is gone.

### Changed

- `FlopsResult` reports `total_flops` and `transcendentals` (XLA counts `sin`, `exp`
  and friends separately); `flops_by_operation` and `num_operations` are removed,
  since XLA reports no per-primitive breakdown and nothing outside the CLI's print
  read them. A reduction over `n` elements now counts `n - 1`, and a convolution
  counts only the taps that touch real data.
- `FlopsCounter.count` raises `FlopsUnavailableError` (a `ValueError`) when the
  function contains a custom call XLA has no cost model for, instead of counting it
  as zero with a warning.

## [0.1.2] - 2026-08-29

### Changed

- **Requires Python 3.12 or later.** jax 0.11.0 dropped 3.11, and this release
  takes that jax line.
- **The `gpu` extra is renamed `cuda12`.** JAX names its own extras for the CUDA
  major version (`cuda12`, `cuda12-local`, `cuda13`) and publishes no `gpu`
  extra. The hand-named `jax-cuda12-pjrt` and `jax-cuda12-plugin` entries are
  replaced by `jax[cuda12]`, which pulls them in; the stricter NVIDIA floors are
  kept deliberately.
- Resolves to jax 0.11.1, jaxlib 0.11.1 and flax 0.12.9, matching the sibling
  packages.
- `optax` is constrained to 0.2.8 or later. calibrax imports optax nowhere, but
  flax does, and below 0.2.8 optax sets a jax config option removed in jax 0.10,
  so importing flax raises `AttributeError` and takes out collection.
- CI builds every environment from the lockfile, and the pinned actions are
  moved to their current majors.

### Added

- A security policy and issue templates.

## [0.1.1] - 2026-04-30

### Added

- Numerical-equivalence tests for representative regression, classification,
  distance, and divergence metrics against scikit-learn and SciPy references.
- Continuous performance checks with a CodSpeed workflow and focused benchmark
  coverage.
- CRPS as a registered Tier 0 regression metric.
- Optional FFmpeg/libvmaf VMAF video-quality metric boundary.
- Stateful metric plotting via the shared publication plotting infrastructure.
- Contributor, release, security, and code-of-conduct documentation.
- Contributor guide pages for project workflow and adding metrics.
- Peer-comparison guide covering TorchMetrics, jax_metrics, ASV, and CodSpeed.
- Dependabot configuration for Python dependencies and GitHub Actions.
- Structured issue templates for bugs, feature requests, and metric requests.
- Manual generated-release automation in the PyPI publish workflow.

### Changed

- Documentation builds now run with `mkdocs build --strict --clean`.
- Documentation dependencies pin Pygments below 2.20 while the current
  mkdocstrings/pymdown highlighting path passes `filename=None`.
- Metrics documentation now distinguishes the 110 registered Tier 0 metrics
  from Tier 1-3 APIs and metric-learning losses.
- GitHub Actions dependencies were updated through Dependabot.
- Release scheduling now stays under operator control: no commit or tag push
  creates a release by itself.

## [0.1.0] - 2026-04-25

### Added

- Initial public Calibrax release.
- JAX-native benchmarking, profiling, statistical analysis, storage, exporter,
  CI regression, monitoring, and metric APIs.
