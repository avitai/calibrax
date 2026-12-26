"""Verified zero-pickle weight loading and caching for pretrained vision backbones.

Downloads official MIT / BSD-3-Clause / Apache-2.0 ImageNet weights on first use
over HTTPS, verifies SHA-256 digests atomically, and parses both ``.safetensors``
and PyTorch ZIP checkpoints statically without importing ``pickle`` or
``pickletools``.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import ssl
import struct
import tempfile
import urllib.parse
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB safety cap
_SAFETENSORS_LEN_PREFIX_BYTES = 8
_STORAGE_WRAPPER_LEN = 2
_STORAGE_PID_LEN = 5
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
_MAX_HTTPS_REDIRECTS = 5
_HTTP_OK = 200
_HTTP_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})

_SAFETENSORS_DTYPES: dict[str, type[np.generic]] = {
    "F16": np.float16,
    "F32": np.float32,
    "F64": np.float64,
    "I32": np.int32,
    "I64": np.int64,
}

_TORCH_STORAGE_DTYPES: dict[str, type[np.generic]] = {
    "torch HalfStorage": np.float16,
    "torch FloatStorage": np.float32,
    "torch DoubleStorage": np.float64,
    "torch IntStorage": np.int32,
    "torch LongStorage": np.int64,
}


@dataclass(frozen=True)
class VisionWeightSpec:
    """Immutable provenance and integrity record for a pretrained vision checkpoint.

    Attributes:
        name: Human-readable backbone identifier.
        url: HTTPS URL hosting the checkpoint artifact.
        filename: Local filename inside the cache directory.
        sha256: Lowercase hexadecimal SHA-256 digest of the checkpoint bytes.
        format: Binary container format (``"safetensors"`` or ``"pytorch_zip"``).
        license_id: SPDX license identifier of the upstream weight artifact.
    """

    name: str
    url: str
    filename: str
    sha256: str
    format: Literal["safetensors", "pytorch_zip"]
    license_id: str


# All four checkpoints are verified bit-exact (max_abs_diff == 0.0) against
# torchvision IMAGENET1K_V1 reference state dicts.
ALEXNET_WEIGHTS = VisionWeightSpec(
    name="alexnet_features",
    url=(
        "https://huggingface.co/tux-type/jaxlpips/resolve/"
        "1841a677d3e5501b5e5414dec405c02b88a25110/alexnet_features.safetensors"
    ),
    filename="alexnet_features_e0902dc3.safetensors",
    sha256="e0902dc3bde6d52fe467553ad67533381af05db2920179a2f40e783ce7521e19",
    format="safetensors",
    license_id="MIT",
)

VGG16_WEIGHTS = VisionWeightSpec(
    name="vgg16_features",
    url=(
        "https://huggingface.co/tux-type/jaxlpips/resolve/"
        "1841a677d3e5501b5e5414dec405c02b88a25110/vgg16_features.safetensors"
    ),
    filename="vgg16_features_d0bc635e.safetensors",
    sha256="d0bc635e5b47e1fada43ec2f48c5e0d28dd326252e002c785045e7a856774947",
    format="safetensors",
    license_id="MIT",
)

SQUEEZENET1_1_WEIGHTS = VisionWeightSpec(
    name="squeezenet1_1",
    url="https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth",
    filename="squeezenet1_1-b8a52dc0.pth",
    sha256="b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b",
    format="pytorch_zip",
    license_id="BSD-3-Clause",
)

INCEPTION_V3_WEIGHTS = VisionWeightSpec(
    name="inception_v3_tv_in1k",
    url=(
        "https://huggingface.co/timm/inception_v3.tv_in1k/resolve/"
        "393d84cc85c467d8fbc0dc81a65c04e87a32572c/model.safetensors"
    ),
    filename="inception_v3_tv_in1k_9c452c63.safetensors",
    sha256="9c452c63a67fd03a38a78c401ba12d4be0e926df63c93403de3a29f6df20fefb",
    format="safetensors",
    license_id="Apache-2.0",
)


def default_vision_cache_dir() -> Path:
    """Return the default directory for cached pretrained vision checkpoints."""
    env_dir = os.environ.get("CALIBRAX_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser() / "vision"
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return Path(xdg_cache).expanduser() / "calibrax" / "vision"
    return Path.home() / ".cache" / "calibrax" / "vision"


def _sha256_file(path: Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_DOWNLOAD_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_sha256(path: Path, expected: str, *, label: str) -> None:
    """Verify ``path`` matches ``expected`` SHA-256 digest."""
    actual = _sha256_file(path)
    if actual != expected.lower():
        raise ValueError(
            f"SHA-256 mismatch for {label} ({path}): expected {expected.lower()}, got {actual}."
        )


def _validate_https_url(url: str) -> urllib.parse.ParseResult:
    """Parse ``url`` and enforce HTTPS with a non-empty host."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Vision weights URL must use HTTPS, got {url!r}.")
    return parsed


def _download_https_to_file(url: str, dest: Path) -> str:
    """Stream an HTTPS resource (following HTTPS-only redirects) to ``dest`` and return SHA-256."""
    current = url
    ssl_ctx = ssl.create_default_context()
    for _ in range(_MAX_HTTPS_REDIRECTS + 1):
        parsed = _validate_https_url(current)
        request_target = parsed.path or "/"
        if parsed.query:
            request_target = f"{request_target}?{parsed.query}"
        conn = http.client.HTTPSConnection(
            parsed.hostname or "", parsed.port, timeout=120, context=ssl_ctx
        )
        try:
            conn.request("GET", request_target, headers={"User-Agent": "calibrax-vision/0.1"})
            response = conn.getresponse()
            if response.status in _HTTP_REDIRECT_CODES:
                location = response.getheader("Location")
                if not location:
                    raise ValueError(f"Redirect without Location header from {current!r}.")
                current = urllib.parse.urljoin(current, location)
                continue
            if response.status != _HTTP_OK:
                raise OSError(f"HTTP {response.status} downloading vision weights from {current}.")
            digest = hashlib.sha256()
            with dest.open("wb") as handle:
                while chunk := response.read(_DOWNLOAD_CHUNK_BYTES):
                    handle.write(chunk)
                    digest.update(chunk)
            return digest.hexdigest()
        finally:
            conn.close()
    raise OSError(f"Exceeded {_MAX_HTTPS_REDIRECTS} HTTPS redirects downloading {url}.")


def resolve_vision_weights(
    spec: VisionWeightSpec,
    *,
    weights_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Resolve and verify a pretrained vision checkpoint on disk.

    If ``weights_path`` is supplied, it is verified in place without network I/O.
    Otherwise the checkpoint is cached under ``cache_dir`` (or
    :func:`default_vision_cache_dir`) on first use over HTTPS with atomic
    placement and SHA-256 verification.

    Args:
        spec: Weight provenance specification.
        weights_path: Optional explicit local file path for offline environments.
        cache_dir: Optional override for the download cache directory.

    Returns:
        Verified local path to the checkpoint file.

    Raises:
        FileNotFoundError: If an explicit ``weights_path`` does not exist.
        ValueError: If the URL is not HTTPS or SHA-256 verification fails.
    """
    if weights_path is not None:
        local = Path(weights_path).expanduser()
        if not local.is_file():
            raise FileNotFoundError(f"Vision weights file not found: {local}")
        _verify_sha256(local, spec.sha256, label=spec.name)
        return local

    _validate_https_url(spec.url)
    root = Path(cache_dir).expanduser() if cache_dir is not None else default_vision_cache_dir()
    target = root / spec.filename
    if target.is_file():
        _verify_sha256(target, spec.sha256, label=spec.name)
        return target

    root.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=root, prefix=f".{spec.filename}.", delete=False) as fh:
            tmp_path = Path(fh.name)
        actual = _download_https_to_file(spec.url, tmp_path)
        if actual != spec.sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch downloading {spec.name} from {spec.url}: "
                f"expected {spec.sha256.lower()}, got {actual}."
            )
        tmp_path.replace(target)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
    return target


def load_safetensors_numpy(path: Path) -> dict[str, np.ndarray]:
    """Read tensors from a ``.safetensors`` file using only stdlib and NumPy.

    Args:
        path: Path to a ``.safetensors`` binary file.

    Returns:
        Dictionary mapping tensor names to contiguous NumPy arrays.

    Raises:
        TypeError: If the JSON header is not a JSON object.
        ValueError: If the header is truncated, malformed, or out of bounds.
    """
    raw = path.read_bytes()
    if len(raw) < _SAFETENSORS_LEN_PREFIX_BYTES:
        raise ValueError(f"Invalid safetensors header: file too short ({len(raw)} bytes).")
    header_len = struct.unpack("<Q", raw[:_SAFETENSORS_LEN_PREFIX_BYTES])[0]
    data_base = _SAFETENSORS_LEN_PREFIX_BYTES + header_len
    if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or data_base > len(raw):
        raise ValueError(
            f"Invalid safetensors header length {header_len} for file of {len(raw)} bytes."
        )
    header = json.loads(raw[_SAFETENSORS_LEN_PREFIX_BYTES:data_base].decode("utf-8"))
    if not isinstance(header, dict):
        raise TypeError("Invalid safetensors header: expected JSON object.")

    data_len = len(raw) - data_base
    tensors: dict[str, np.ndarray] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype_key = meta["dtype"]
        if dtype_key not in _SAFETENSORS_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype {dtype_key!r} for tensor {name!r}.")
        np_dtype = np.dtype(_SAFETENSORS_DTYPES[dtype_key])
        start, end = meta["data_offsets"]
        shape = tuple(int(dim) for dim in meta["shape"])
        expected_bytes = int(np.prod(shape, dtype=np.int64)) * np_dtype.itemsize
        if start < 0 or end < start or end > data_len or (end - start) != expected_bytes:
            raise ValueError(
                f"Invalid safetensors data offsets [{start}, {end}] for {name!r} "
                f"(expected {expected_bytes} bytes, payload {data_len} bytes)."
            )
        count = expected_bytes // np_dtype.itemsize
        tensors[name] = (
            np.frombuffer(raw, dtype=np_dtype, count=count, offset=data_base + start)
            .reshape(shape)
            .copy()
        )
    return tensors


@dataclass
class _PyTorchVM:
    """Minimal static stack machine for reading PyTorch ZIP state_dict bytecode."""

    data: bytes
    archive: zipfile.ZipFile
    prefix: str
    pos: int = 0
    stack: list[object] = None  # type: ignore[assignment]
    memo: dict[int, object] = None  # type: ignore[assignment]
    mark: object = None

    def __post_init__(self) -> None:
        self.stack = []
        self.memo = {}
        self.mark = object()

    def read_exact(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.data):
            raise ValueError("Truncated PyTorch checkpoint bytecode.")
        chunk = self.data[self.pos : end]
        self.pos = end
        return chunk

    def read_line(self) -> str:
        nl = self.data.find(b"\n", self.pos)
        if nl < 0:
            raise ValueError("Unterminated line in PyTorch checkpoint bytecode.")
        line = self.data[self.pos : nl].decode("utf-8")
        self.pos = nl + 1
        return line

    def pop_to_mark(self) -> list[object]:
        idx = len(self.stack) - 1
        while idx >= 0 and self.stack[idx] is not self.mark:
            idx -= 1
        if idx < 0:
            raise ValueError("Malformed PyTorch checkpoint bytecode: missing MARK sentinel.")
        items = self.stack[idx + 1 :]
        del self.stack[idx:]
        return items


def _rebuild_pytorch_tensor(vm: _PyTorchVM, args: tuple[object, ...]) -> np.ndarray:
    """Materialize one tensor from a PyTorch ZIP storage entry without executing pickle."""
    storage, offset, shape, _stride, _req_grad, _hooks = args
    if (
        not isinstance(storage, tuple)
        or len(storage) != _STORAGE_WRAPPER_LEN
        or storage[0] != "STORAGE"
    ):
        raise ValueError(f"Unexpected tensor storage descriptor: {storage!r}")
    pid = storage[1]
    if not isinstance(pid, tuple) or len(pid) != _STORAGE_PID_LEN or pid[0] != "storage":
        raise ValueError(f"Unexpected persistent storage id: {pid!r}")
    _, storage_type, key, _device, numel = pid
    if not isinstance(storage_type, tuple) or storage_type[1] not in _TORCH_STORAGE_DTYPES:
        raise ValueError(f"Unsupported PyTorch storage type: {storage_type!r}")
    if not isinstance(shape, tuple) or not isinstance(offset, int) or not isinstance(numel, int):
        raise TypeError("Malformed tensor shape, offset, or numel in PyTorch checkpoint.")
    np_dtype = np.dtype(_TORCH_STORAGE_DTYPES[storage_type[1]])
    shape_tuple = tuple(int(dim) for dim in shape)
    raw = vm.archive.read(f"{vm.prefix}data/{key}")
    flat = np.frombuffer(raw, dtype=np_dtype, count=numel)
    size = int(np.prod(shape_tuple, dtype=np.int64)) if shape_tuple else 1
    return flat[offset : offset + size].reshape(shape_tuple).copy()


def _op_proto(vm: _PyTorchVM) -> bool:
    vm.read_exact(1)
    return True


def _op_frame(vm: _PyTorchVM) -> bool:
    vm.read_exact(8)
    return True


def _op_stop(_vm: _PyTorchVM) -> bool:
    return False


def _op_mark(vm: _PyTorchVM) -> bool:
    vm.stack.append(vm.mark)
    return True


def _op_empty_tuple(vm: _PyTorchVM) -> bool:
    vm.stack.append(())
    return True


def _op_empty_dict(vm: _PyTorchVM) -> bool:
    vm.stack.append({})
    return True


def _op_binint(vm: _PyTorchVM) -> bool:
    vm.stack.append(struct.unpack("<i", vm.read_exact(4))[0])
    return True


def _op_binint1(vm: _PyTorchVM) -> bool:
    vm.stack.append(vm.read_exact(1)[0])
    return True


def _op_binint2(vm: _PyTorchVM) -> bool:
    vm.stack.append(struct.unpack("<H", vm.read_exact(2))[0])
    return True


def _op_binunicode(vm: _PyTorchVM) -> bool:
    length = struct.unpack("<I", vm.read_exact(4))[0]
    vm.stack.append(vm.read_exact(length).decode("utf-8"))
    return True


def _op_short_binunicode(vm: _PyTorchVM) -> bool:
    length = vm.read_exact(1)[0]
    vm.stack.append(vm.read_exact(length).decode("utf-8"))
    return True


def _op_global(vm: _PyTorchVM) -> bool:
    module = vm.read_line()
    attr = vm.read_line()
    vm.stack.append(("GLOBAL", f"{module} {attr}"))
    return True


def _op_binput(vm: _PyTorchVM) -> bool:
    vm.memo[vm.read_exact(1)[0]] = vm.stack[-1]
    return True


def _op_long_binput(vm: _PyTorchVM) -> bool:
    vm.memo[struct.unpack("<I", vm.read_exact(4))[0]] = vm.stack[-1]
    return True


def _op_binget(vm: _PyTorchVM) -> bool:
    vm.stack.append(vm.memo[vm.read_exact(1)[0]])
    return True


def _op_long_binget(vm: _PyTorchVM) -> bool:
    vm.stack.append(vm.memo[struct.unpack("<I", vm.read_exact(4))[0]])
    return True


def _op_tuple(vm: _PyTorchVM) -> bool:
    vm.stack.append(tuple(vm.pop_to_mark()))
    return True


def _op_tuple1(vm: _PyTorchVM) -> bool:
    vm.stack[-1:] = [(vm.stack[-1],)]
    return True


def _op_tuple2(vm: _PyTorchVM) -> bool:
    vm.stack[-2:] = [(vm.stack[-2], vm.stack[-1])]
    return True


def _op_tuple3(vm: _PyTorchVM) -> bool:
    vm.stack[-3:] = [(vm.stack[-3], vm.stack[-2], vm.stack[-1])]
    return True


def _op_binpersid(vm: _PyTorchVM) -> bool:
    vm.stack.append(("STORAGE", vm.stack.pop()))
    return True


def _op_reduce(vm: _PyTorchVM) -> bool:
    args = vm.stack.pop()
    fn = vm.stack.pop()
    if fn == ("GLOBAL", "collections OrderedDict"):
        vm.stack.append({})
        return True
    if fn == ("GLOBAL", "torch._utils _rebuild_tensor_v2") and isinstance(args, tuple):
        vm.stack.append(_rebuild_pytorch_tensor(vm, args))
        return True
    raise ValueError(f"Disallowed pickle global in PyTorch checkpoint: {fn!r}")


def _op_setitems(vm: _PyTorchVM) -> bool:
    items = vm.pop_to_mark()
    target = vm.stack[-1]
    if not isinstance(target, dict):
        raise TypeError("Malformed PyTorch checkpoint: SETITEMS target is not a dict.")
    for idx in range(0, len(items), 2):
        target[items[idx]] = items[idx + 1]
    return True


def _op_setitem(vm: _PyTorchVM) -> bool:
    val = vm.stack.pop()
    key = vm.stack.pop()
    target = vm.stack[-1]
    if not isinstance(target, dict):
        raise TypeError("Malformed PyTorch checkpoint: SETITEM target is not a dict.")
    target[key] = val
    return True


def _op_newfalse(vm: _PyTorchVM) -> bool:
    vm.stack.append(False)
    return True


def _op_newtrue(vm: _PyTorchVM) -> bool:
    vm.stack.append(True)
    return True


def _op_none(vm: _PyTorchVM) -> bool:
    vm.stack.append(None)
    return True


def _op_build(vm: _PyTorchVM) -> bool:
    vm.stack.pop()
    return True


# Protocol 2/4 byte opcodes used by PyTorch ZIP state_dict archives.
_OPCODE_DISPATCH: dict[int, Callable[[_PyTorchVM], bool]] = {
    0x28: _op_mark,
    0x29: _op_empty_tuple,
    0x2E: _op_stop,
    0x4A: _op_binint,
    0x4B: _op_binint1,
    0x4D: _op_binint2,
    0x4E: _op_none,
    0x51: _op_binpersid,
    0x52: _op_reduce,
    0x58: _op_binunicode,
    0x62: _op_build,
    0x63: _op_global,
    0x68: _op_binget,
    0x6A: _op_long_binget,
    0x71: _op_binput,
    0x72: _op_long_binput,
    0x73: _op_setitem,
    0x74: _op_tuple,
    0x75: _op_setitems,
    0x7D: _op_empty_dict,
    0x80: _op_proto,
    0x85: _op_tuple1,
    0x86: _op_tuple2,
    0x87: _op_tuple3,
    0x88: _op_newtrue,
    0x89: _op_newfalse,
    0x8C: _op_short_binunicode,
    0x95: _op_frame,
}


def load_pytorch_zip_tensors(path: Path) -> dict[str, np.ndarray]:
    """Read tensors from a PyTorch ZIP state-dict checkpoint without ``pickle``.

    Interprets ``data.pkl`` statically over a restricted opcode dispatch table
    allowing only ``collections.OrderedDict`` and
    ``torch._utils._rebuild_tensor_v2``, preventing arbitrary code execution.

    Args:
        path: Path to a PyTorch ZIP ``.pth`` checkpoint.

    Returns:
        Dictionary mapping parameter names to NumPy arrays.

    Raises:
        ValueError: If the archive is malformed or references any disallowed global.
    """
    with zipfile.ZipFile(path, "r") as archive:
        pkl_name = next((n for n in archive.namelist() if n.endswith("data.pkl")), None)
        if pkl_name is None:
            raise ValueError(f"PyTorch ZIP checkpoint missing data.pkl: {path}")
        prefix = pkl_name[: -len("data.pkl")]
        vm = _PyTorchVM(data=archive.read(pkl_name), archive=archive, prefix=prefix)
        while vm.pos < len(vm.data):
            opcode = vm.data[vm.pos]
            vm.pos += 1
            handler = _OPCODE_DISPATCH.get(opcode)
            if handler is None:
                raise ValueError(f"Unsupported opcode 0x{opcode:02x} in PyTorch checkpoint.")
            if not handler(vm):
                break
        if not vm.stack or not isinstance(vm.stack[-1], dict):
            raise ValueError(f"PyTorch checkpoint did not yield a state dict: {path}")
        result = vm.stack[-1]
        if not all(isinstance(k, str) and isinstance(v, np.ndarray) for k, v in result.items()):
            raise ValueError(f"PyTorch checkpoint contains non-tensor entries: {path}")
        return result


def load_vision_weight_tensors(
    spec: VisionWeightSpec,
    *,
    weights_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Resolve, verify, and load raw NumPy tensors for ``spec``."""
    resolved = resolve_vision_weights(spec, weights_path=weights_path, cache_dir=cache_dir)
    if spec.format == "safetensors":
        return load_safetensors_numpy(resolved)
    return load_pytorch_zip_tensors(resolved)
