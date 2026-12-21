# calibrax.metrics.kernels

Positive-definite kernels for kernel two-sample statistics such as MMD. Each kernel is a frozen
dataclass registered as a JAX pytree: its hyperparameters are array leaves, so one compiled
function serves every bandwidth and a kernel can be passed through `jit`, `vmap` and `grad`,
while the polynomial degree is a static field.

```python
import jax.numpy as jnp
from calibrax.metrics.functional import mmd
from calibrax.metrics.kernels import GaussianKernel

x = jnp.zeros((64, 3))
y = jnp.ones((48, 3))
value = mmd(x, y, kernel=GaussianKernel(bandwidth=1.0))
```

::: calibrax.metrics.kernels
    options:
      show_source: false
      show_root_heading: false
      members_order: source
      docstring_style: google
      show_signature_annotations: true
