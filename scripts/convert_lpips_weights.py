#!/usr/bin/env python3
r"""Convert lpips 0.1.4 v0.1 calibration weights and generate parity fixtures.

Reads the three published v0.1 linear calibration checkpoints (``alex.pth``,
``vgg.pth``, ``squeeze.pth``) from the ``lpips`` 0.1.4 distribution
(BSD-2-Clause, Zhang et al., CVPR 2018), verifies each file's SHA-256 digest
before loading, writes NumPy ``.npz`` archives under
``src/calibrax/metrics/plugins/_lpips_weights/``, and computes fixed-feature
parity fixtures with the reference ``lpips`` 0.1.4 equations under
``tests/metrics/plugins/fixtures/lpips_v01_reference.npz``.

Usage:
    uv run --no-project --with torch --with numpy \\
        --index-strategy unsafe-best-match \\
        --extra-index-url https://download.pytorch.org/whl/cpu \\
        python scripts/convert_lpips_weights.py \\
        --weights-dir /path/to/lpips/weights/v0.1
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch


_EXPECTED_SHA256: dict[str, str] = {
    "alex": "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0",
    "vgg": "a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868",
    "squeeze": "4a5350f23600cb79923ce65bb07cbf57dca461329894153e05a1346bd531cf76",
}

_BACKBONE_CHANNELS: dict[str, tuple[int, ...]] = {
    "alex": (64, 192, 384, 256, 256),
    "vgg": (64, 128, 256, 512, 512),
    "squeeze": (64, 128, 256, 384, 384, 512, 512),
}

_SCALING_SHIFT = np.array([-0.030, -0.088, -0.188], dtype=np.float32)
_SCALING_SCALE = np.array([0.458, 0.448, 0.450], dtype=np.float32)


def _sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _normalize_tensor_ref(feat_nchw: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Reference ``lpips.normalize_tensor`` from ``lpips`` 0.1.4 (``lpips/__init__.py:13-15``)."""
    norm_factor = torch.sqrt(torch.sum(feat_nchw**2, dim=1, keepdim=True))
    return feat_nchw / (norm_factor + eps)


def _convert_backbone(
    backbone: str,
    pth_path: Path,
    out_dir: Path,
) -> list[torch.Tensor]:
    """Verify, convert, and save one backbone's v0.1 calibration weights."""
    actual = _sha256_file(pth_path)
    expected = _EXPECTED_SHA256[backbone]
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {pth_path}: got {actual}, expected {expected}")

    # Legacy pre-1.6 PyTorch checkpoints require weights_only=False after digest verification.
    state_dict = torch.load(pth_path, map_location="cpu", weights_only=False)
    channels = _BACKBONE_CHANNELS[backbone]
    arrays: dict[str, np.ndarray] = {}
    conv_weights: list[torch.Tensor] = []
    for idx, ch in enumerate(channels):
        key = f"lin{idx}.model.1.weight"
        tensor = state_dict[key].detach().cpu().to(dtype=torch.float32)
        if tuple(tensor.shape) != (1, ch, 1, 1):
            raise ValueError(f"{backbone} {key} shape {tuple(tensor.shape)} != (1, {ch}, 1, 1)")
        if bool((tensor < 0).any()):
            raise ValueError(f"{backbone} {key} contains negative calibration weights")
        conv_weights.append(tensor)
        arrays[f"layer_{idx}"] = tensor.reshape(ch).numpy()

    out_path = out_dir / f"{backbone}_v0.1.npz"
    np.savez(out_path, **arrays)
    print(f"Wrote {out_path} ({len(channels)} layers)")
    return conv_weights


def _build_reference_fixtures(
    all_weights: dict[str, list[torch.Tensor]],
    fixture_path: Path,
) -> None:
    """Compute reference lpips 0.1.4 outputs on fixed synthetic feature maps."""
    rng = np.random.default_rng(20180139)
    fixture_arrays: dict[str, np.ndarray] = {}

    # Fixed images for ScalingLayer parity check (both [-1, 1] and [0, 1] inputs).
    img_m1_1 = rng.uniform(-1.0, 1.0, size=(2, 4, 4, 3)).astype(np.float32)
    img_0_1 = rng.uniform(0.0, 1.0, size=(2, 4, 4, 3)).astype(np.float32)
    shift_t = torch.tensor(_SCALING_SHIFT, dtype=torch.float32)[None, :, None, None]
    scale_t = torch.tensor(_SCALING_SCALE, dtype=torch.float32)[None, :, None, None]
    scaled_m1_1 = (
        ((torch.from_numpy(img_m1_1).permute(0, 3, 1, 2) - shift_t) / scale_t)
        .permute(0, 2, 3, 1)
        .numpy()
    )
    scaled_0_1 = (
        (((2.0 * torch.from_numpy(img_0_1).permute(0, 3, 1, 2) - 1.0) - shift_t) / scale_t)
        .permute(0, 2, 3, 1)
        .numpy()
    )
    fixture_arrays["scaling_in_m1_1"] = img_m1_1
    fixture_arrays["scaling_out_m1_1"] = scaled_m1_1
    fixture_arrays["scaling_in_0_1"] = img_0_1
    fixture_arrays["scaling_out_0_1"] = scaled_0_1

    for backbone, weights in all_weights.items():
        channels = _BACKBONE_CHANNELS[backbone]
        batch = 3
        spatial = 2
        total_ref = torch.zeros(batch, dtype=torch.float32)
        for idx, (ch, w_conv) in enumerate(zip(channels, weights, strict=True)):
            feat_a = rng.standard_normal((batch, spatial, spatial, ch)).astype(np.float32)
            feat_b = rng.standard_normal((batch, spatial, spatial, ch)).astype(np.float32)
            # Sample 1: exact identical pair -> must score 0.0.
            feat_b[1] = feat_a[1]
            # Sample 2 pixel (0, 0): exact zero feature vector -> tests eps normalization guard.
            feat_a[2, 0, 0, :] = 0.0
            feat_b[2, 0, 0, :] = 0.0

            fixture_arrays[f"{backbone}_feat_a_{idx}"] = feat_a
            fixture_arrays[f"{backbone}_feat_b_{idx}"] = feat_b

            t_a = torch.from_numpy(feat_a).permute(0, 3, 1, 2)
            t_b = torch.from_numpy(feat_b).permute(0, 3, 1, 2)
            diff = (_normalize_tensor_ref(t_a) - _normalize_tensor_ref(t_b)) ** 2
            weighted = torch.nn.functional.conv2d(diff, w_conv, bias=None, stride=1, padding=0)
            total_ref = total_ref + weighted.mean(dim=(2, 3)).reshape(batch)

        fixture_arrays[f"{backbone}_expected"] = total_ref.numpy()

    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(fixture_path, **fixture_arrays)
    print(f"Wrote {fixture_path} ({len(fixture_arrays)} arrays)")


def main() -> None:
    """Run weight conversion and reference fixture generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights-dir",
        type=Path,
        required=True,
        help="Directory containing lpips 0.1.4 weights/v0.1/{alex,vgg,squeeze}.pth.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "src/calibrax/metrics/plugins/_lpips_weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    fixture_path = repo_root / "tests/metrics/plugins/fixtures/lpips_v01_reference.npz"

    all_weights: dict[str, list[torch.Tensor]] = {}
    for backbone in ("alex", "vgg", "squeeze"):
        all_weights[backbone] = _convert_backbone(
            backbone, args.weights_dir / f"{backbone}.pth", out_dir
        )
    _build_reference_fixtures(all_weights, fixture_path)


if __name__ == "__main__":
    main()
