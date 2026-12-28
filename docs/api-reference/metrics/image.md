# calibrax.metrics.functional.image

Image quality metrics for comparing generated or reconstructed images
against references. Tier 0 functions include PSNR, SSIM, MS-SSIM, and
Vendi Score -- all pure JAX with no external dependencies.

::: calibrax.metrics.functional.image
    options:
      show_source: false
      show_root_heading: false
      members_order: source
      docstring_style: google
      show_signature_annotations: true

## Plugin Metrics (Tier 1-2)

FID, Inception Score, and LPIPS ship with built-in pretrained Flax NNX vision
backbones (`AlexNetFeatures`, `VGG16Features`, `SqueezeNetFeatures`, and
`InceptionV3Features`) whose ImageNet checkpoints are cached with SHA-256
verification and zero-pickle loading. For raw-image evaluation with
`FIDMetric`, `InceptionScoreMetric`, or `LPIPSMetric`, attach the backbone at
construction via `load_backbone=True` or `feature_extractor=...`; default
construction skips backbone weight loading for feature- or probability-space
evaluation and keeps module structure fixed under JAX/NNX transforms.

```python
from calibrax.metrics.plugins.image import (
    AlexNetFeatures,
    FIDMetric,
    InceptionScoreMetric,
    InceptionV3Features,
    LPIPSMetric,
    SqueezeNetFeatures,
    VGG16Features,
)
```

See [Stateful Metrics](stateful.md) for the base class API.
