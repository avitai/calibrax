#!/usr/bin/env python3
r"""Convert lpips 0.1.4 v0.1 calibration weights and generate float64 parity fixtures.

Reads the three published v0.1 linear calibration checkpoints (``alex.pth``,
``vgg.pth``, ``squeeze.pth``) from the ``lpips`` 0.1.4 package (BSD-2-Clause,
Zhang et al., CVPR 2018), verifies each file's SHA-256 digest before loading,
writes NumPy ``.npz`` archives under
``src/calibrax/metrics/plugins/_lpips_weights/``, and computes float64 parity
fixtures directly through ``lpips.normalize_tensor``,
``lpips.lpips.spatial_average``, and the ``scaling_layer`` / ``lins`` modules
of ``lpips.LPIPS(net=backbone, pretrained=True, pnet_rand=True).double()``
under ``tests/metrics/plugins/fixtures/lpips_v01_reference.npz``.

Usage:
    uv run --no-project --with lpips==0.1.4 --with torch --with torchvision --with numpy \\
        --index-strategy unsafe-best-match \\
        --extra-index-url https://download.pytorch.org/whl/cpu \\
        python scripts/convert_lpips_weights.py
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import lpips
import numpy as np
import torch
from lpips.lpips import spatial_average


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


def _sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _default_weights_dir() -> Path:
    """Return the bundled ``weights/v0.1`` directory from the installed ``lpips`` package."""
    return Path(lpips.__file__).resolve().parent / "weights" / "v0.1"


def _convert_backbone(
    backbone: str,
    pth_path: Path,
    out_dir: Path,
) -> lpips.LPIPS:
    """Verify, convert, and save one backbone's v0.1 calibration weights."""
    actual = _sha256_file(pth_path)
    expected = _EXPECTED_SHA256[backbone]
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {pth_path}: got {actual}, expected {expected}")

    model = (
        lpips.LPIPS(
            net=backbone,
            pretrained=False,
            pnet_rand=True,
            verbose=False,
        )
        .double()
        .eval()
    )
    # Legacy pre-1.6 PyTorch checkpoints require weights_only=False after SHA-256 verification.
    state_dict = torch.load(pth_path, map_location="cpu", weights_only=False)
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"{backbone} unexpected checkpoint keys: {incompatible.unexpected_keys}")
    model = model.double().eval()
    channels = _BACKBONE_CHANNELS[backbone]
    if len(model.lins) != len(channels):
        raise ValueError(f"{backbone} expected {len(channels)} lin layers, got {len(model.lins)}")

    arrays: dict[str, np.ndarray] = {}
    for idx, (ch, lin_layer) in enumerate(zip(channels, model.lins, strict=True)):
        tensor = lin_layer.model[1].weight.detach().cpu().to(dtype=torch.float32)
        if tuple(tensor.shape) != (1, ch, 1, 1):
            raise ValueError(f"{backbone} lin{idx} shape {tuple(tensor.shape)} != (1, {ch}, 1, 1)")
        if bool((tensor < 0).any()):
            raise ValueError(f"{backbone} lin{idx} contains negative calibration weights")
        arrays[f"layer_{idx}"] = tensor.reshape(ch).numpy()

    out_path = out_dir / f"{backbone}_v0.1.npz"
    np.savez(out_path, **arrays)
    print(f"Wrote {out_path} ({len(channels)} layers)")
    return model


def _build_reference_fixtures(
    models: dict[str, lpips.LPIPS],
    fixture_path: Path,
) -> None:
    """Compute float64 reference lpips 0.1.4 outputs directly through the lpips package."""
    rng = np.random.default_rng(20180139)
    fixture_arrays: dict[str, np.ndarray] = {}

    # Fixed float32 images evaluated through lpips.LPIPS.scaling_layer in float64.
    img_m1_1 = rng.uniform(-1.0, 1.0, size=(2, 4, 4, 3)).astype(np.float32)
    img_0_1 = rng.uniform(0.0, 1.0, size=(2, 4, 4, 3)).astype(np.float32)
    scaling_layer = models["vgg"].scaling_layer
    with torch.no_grad():
        t_m1_1 = torch.from_numpy(img_m1_1.astype(np.float64)).permute(0, 3, 1, 2)
        t_0_1 = 2.0 * torch.from_numpy(img_0_1.astype(np.float64)).permute(0, 3, 1, 2) - 1.0
        scaled_m1_1 = scaling_layer(t_m1_1).permute(0, 2, 3, 1).cpu().numpy()
        scaled_0_1 = scaling_layer(t_0_1).permute(0, 2, 3, 1).cpu().numpy()

    fixture_arrays["scaling_in_m1_1"] = img_m1_1
    fixture_arrays["scaling_out_m1_1"] = scaled_m1_1
    fixture_arrays["scaling_in_0_1"] = img_0_1
    fixture_arrays["scaling_out_0_1"] = scaled_0_1

    with torch.no_grad():
        for backbone, model in models.items():
            channels = _BACKBONE_CHANNELS[backbone]
            batch = 3
            spatial = 2
            res: list[torch.Tensor] = []
            for idx, ch in enumerate(channels):
                feat_a = rng.standard_normal((batch, spatial, spatial, ch)).astype(np.float32)
                feat_b = rng.standard_normal((batch, spatial, spatial, ch)).astype(np.float32)
                # Sample 1: exact identical pair -> must score 0.0.
                feat_b[1] = feat_a[1]
                # Sample 2 pixel (0, 0): exact zero feature vector -> tests eps guard.
                feat_a[2, 0, 0, :] = 0.0
                feat_b[2, 0, 0, :] = 0.0

                fixture_arrays[f"{backbone}_feat_a_{idx}"] = feat_a
                fixture_arrays[f"{backbone}_feat_b_{idx}"] = feat_b

                t_a = torch.from_numpy(feat_a.astype(np.float64)).permute(0, 3, 1, 2)
                t_b = torch.from_numpy(feat_b.astype(np.float64)).permute(0, 3, 1, 2)
                diff = (lpips.normalize_tensor(t_a) - lpips.normalize_tensor(t_b)) ** 2
                res.append(spatial_average(model.lins[idx](diff), keepdim=True))

            total_ref = res[0]
            for layer_val in res[1:]:
                total_ref = total_ref + layer_val
            fixture_arrays[f"{backbone}_expected"] = total_ref.reshape(batch).cpu().numpy()

    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(fixture_path, **fixture_arrays)
    print(f"Wrote {fixture_path} ({len(fixture_arrays)} arrays)")


def main() -> None:
    """Run weight conversion and float64 reference fixture generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="Directory containing lpips 0.1.4 weights/v0.1/{alex,vgg,squeeze}.pth "
        "(defaults to the installed lpips package directory).",
    )
    args = parser.parse_args()
    weights_dir = _default_weights_dir() if args.weights_dir is None else args.weights_dir

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "src/calibrax/metrics/plugins/_lpips_weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    fixture_path = repo_root / "tests/metrics/plugins/fixtures/lpips_v01_reference.npz"

    models: dict[str, lpips.LPIPS] = {}
    for backbone in ("alex", "vgg", "squeeze"):
        models[backbone] = _convert_backbone(backbone, weights_dir / f"{backbone}.pth", out_dir)
    _build_reference_fixtures(models, fixture_path)


if __name__ == "__main__":
    main()
