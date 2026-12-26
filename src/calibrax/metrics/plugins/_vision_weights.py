"""Verified zero-pickle weight loading and caching for pretrained vision backbones.

Downloads official MIT / BSD-3-Clause / Apache-2.0 ImageNet and FID InceptionV3
weights on first use via ``pooch`` with SHA-256 verification and atomic cache
placement, and parses ``.safetensors``, PyTorch ZIP, and PyTorch legacy
non-ZIP checkpoints statically without importing ``pickle`` or ``pickletools``. This module is the
``pooch`` integration: it requires the ``vision`` extra, and importing it
without ``pooch`` raises ``ImportError`` naming ``calibrax[vision]``.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import urllib.parse
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeGuard

import numpy as np


try:
    import pooch
except ImportError as error:
    msg = 'calibrax.metrics.plugins._vision_weights needs pooch: uv pip install "calibrax[vision]"'
    raise ImportError(msg) from error


_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB safety cap
_SAFETENSORS_LEN_PREFIX_BYTES = 8
_STORAGE_WRAPPER_LEN = 2
_ZIP_STORAGE_PID_LEN = 5
_LEGACY_STORAGE_PID_LEN = 6
_PYTORCH_LEGACY_MAGIC_NUMBER = 0x1950A86A20F9469CFC6C  # torch.serialization.MAGIC_NUMBER
_PYTORCH_LEGACY_PROTOCOL_VERSION = 1001  # torch.serialization.PROTOCOL_VERSION
_LEGACY_NUMEL_PREFIX_BYTES = 8
_HASH_CHUNK_BYTES = 1024 * 1024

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
        format: Binary container format (``"safetensors"``, ``"pytorch_zip"``, or
            ``"pytorch_legacy"``).
        license_id: SPDX license identifier of the upstream weight artifact.
    """

    name: str
    url: str
    filename: str
    sha256: str
    format: Literal["safetensors", "pytorch_zip", "pytorch_legacy"]
    license_id: str


# LPIPS backbones are verified bit-exact (max_abs_diff == 0.0) against
# torchvision IMAGENET1K_V1 reference state dicts; FID InceptionV3 is verified
# bit-exact (max_abs_diff == 0.0 across all 566 tensors) against mseitzer/pytorch-fid
# pt_inception-2015-12-05-6726825d.pth (TensorFlow 2015-12-05 InceptionV3, Apache-2.0).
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
    name="fid_inception_v3",
    url=(
        "https://github.com/mseitzer/pytorch-fid/releases/download/"
        "fid_weights/pt_inception-2015-12-05-6726825d.pth"
    ),
    filename="pt_inception-2015-12-05-6726825d.pth",
    sha256="6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2",
    format="pytorch_legacy",
    license_id="Apache-2.0",
)

ALL_VISION_WEIGHTS: tuple[VisionWeightSpec, ...] = (
    ALEXNET_WEIGHTS,
    VGG16_WEIGHTS,
    SQUEEZENET1_1_WEIGHTS,
    INCEPTION_V3_WEIGHTS,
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
        while chunk := handle.read(_HASH_CHUNK_BYTES):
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


def resolve_vision_weights(
    spec: VisionWeightSpec,
    *,
    weights_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Resolve and verify a pretrained vision checkpoint on disk.

    If ``weights_path`` is supplied, it is verified in place without network I/O.
    Otherwise the checkpoint is downloaded and cached under ``cache_dir`` (or
    :func:`default_vision_cache_dir`) through ``pooch.retrieve`` with SHA-256
    verification and atomic placement.

    Args:
        spec: Weight provenance specification.
        weights_path: Optional explicit local file path for offline environments.
        cache_dir: Optional override for the download cache directory.

    Returns:
        Verified local path to the checkpoint file.

    Raises:
        FileNotFoundError: If an explicit ``weights_path`` does not exist.
    """
    if weights_path is not None:
        local = Path(weights_path).expanduser()
        if not local.is_file():
            raise FileNotFoundError(f"Vision weights file not found: {local}")
        _verify_sha256(local, spec.sha256, label=spec.name)
        return local

    _validate_https_url(spec.url)
    root = Path(cache_dir).expanduser() if cache_dir is not None else default_vision_cache_dir()
    downloaded = pooch.retrieve(
        url=spec.url,
        known_hash=f"sha256:{spec.sha256.lower()}",
        fname=spec.filename,
        path=root,
        progressbar=False,
    )
    return Path(downloaded)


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


@dataclass(frozen=True)
class _TensorDescriptor:
    """Deferred tensor metadata parsed statically from PyTorch state_dict bytecode."""

    storage_key: str
    dtype: np.dtype[np.generic]
    numel: int
    offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]


@dataclass
class _PyTorchVM:
    """Minimal static stack machine for reading PyTorch state_dict bytecode."""

    data: bytes
    pos: int = 0
    stack: list[object] = field(default_factory=list)
    memo: dict[int, object] = field(default_factory=dict)
    storages: dict[str, tuple[np.dtype[np.generic], int]] = field(default_factory=dict)
    mark: object = field(default_factory=object)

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


def _is_plain_nonneg_int(value: object) -> TypeGuard[int]:
    """Return True if ``value`` is a non-negative plain ``int`` (excluding ``bool``)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _parse_storage_pid(storage: object) -> tuple[str, np.dtype[np.generic], int]:
    """Validate a PyTorch persistent storage descriptor for ZIP or legacy containers."""
    if (
        not isinstance(storage, tuple)
        or len(storage) != _STORAGE_WRAPPER_LEN
        or storage[0] != "STORAGE"
    ):
        raise ValueError(f"Unexpected tensor storage descriptor: {storage!r}")
    pid = storage[1]
    if not isinstance(pid, tuple) or not pid or pid[0] != "storage":
        raise ValueError(f"Unexpected persistent storage id: {pid!r}")
    if len(pid) == _ZIP_STORAGE_PID_LEN:
        _, storage_type, key, _device, numel = pid
    elif len(pid) == _LEGACY_STORAGE_PID_LEN:
        _, storage_type, key, _device, numel, view_metadata = pid
        if view_metadata is not None:
            raise ValueError(f"Unsupported legacy storage view metadata: {view_metadata!r}")
    else:
        raise ValueError(f"Unexpected persistent storage id length {len(pid)}: {pid!r}")
    if not isinstance(storage_type, tuple) or storage_type[1] not in _TORCH_STORAGE_DTYPES:
        raise ValueError(f"Unsupported PyTorch storage type: {storage_type!r}")
    if not isinstance(key, str) or not _is_plain_nonneg_int(numel):
        raise TypeError("Malformed storage key or numel in PyTorch checkpoint.")
    return key, np.dtype(_TORCH_STORAGE_DTYPES[storage_type[1]]), int(numel)


def _build_tensor_descriptor(vm: _PyTorchVM, args: tuple[object, ...]) -> _TensorDescriptor:
    """Parse one ``_rebuild_tensor_v2`` call into a validated deferred descriptor."""
    storage, offset, shape, stride, _req_grad, _hooks = args
    key, np_dtype, numel = _parse_storage_pid(storage)
    if (
        not _is_plain_nonneg_int(offset)
        or not isinstance(shape, tuple)
        or not isinstance(stride, tuple)
    ):
        raise TypeError("Malformed tensor shape, stride, or offset in PyTorch checkpoint.")
    if len(shape) != len(stride):
        raise TypeError("Malformed tensor shape, stride, or offset in PyTorch checkpoint.")
    shape_ints: list[int] = []
    stride_ints: list[int] = []
    for dim, step in zip(shape, stride, strict=True):
        if not _is_plain_nonneg_int(dim) or not _is_plain_nonneg_int(step):
            raise TypeError("Malformed tensor shape, stride, or offset in PyTorch checkpoint.")
        shape_ints.append(dim)
        stride_ints.append(step)
    prev = vm.storages.get(key)
    if prev is not None and prev != (np_dtype, numel):
        raise ValueError(
            f"Conflicting storage metadata for key {key!r}: {prev} vs {(np_dtype, numel)}"
        )
    vm.storages[key] = (np_dtype, numel)
    return _TensorDescriptor(
        storage_key=key,
        dtype=np_dtype,
        numel=numel,
        offset=offset,
        shape=tuple(shape_ints),
        stride=tuple(stride_ints),
    )


def _materialize_tensor(raw: bytes | memoryview, desc: _TensorDescriptor) -> np.ndarray:
    """Materialize a contiguous C-order NumPy array from raw storage bytes and strides."""
    itemsize = desc.dtype.itemsize
    required_bytes = desc.numel * itemsize
    if len(raw) < required_bytes:
        raise ValueError(
            f"Truncated storage {desc.storage_key!r}: expected {required_bytes} bytes, got {len(raw)}."
        )
    if any(dim == 0 for dim in desc.shape):
        return np.empty(desc.shape, dtype=desc.dtype)
    max_idx = desc.offset + sum(
        (dim - 1) * step for dim, step in zip(desc.shape, desc.stride, strict=True)
    )
    if max_idx >= desc.numel:
        raise ValueError(
            f"Tensor index {max_idx} out of bounds for storage {desc.storage_key!r} (numel={desc.numel})."
        )
    byte_strides = tuple(step * itemsize for step in desc.stride)
    view: np.ndarray = np.ndarray(
        shape=desc.shape,
        dtype=desc.dtype,
        buffer=raw,
        offset=desc.offset * itemsize,
        strides=byte_strides,
    )
    return view.copy(order="C")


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


def _op_empty_list(vm: _PyTorchVM) -> bool:
    vm.stack.append([])
    return True


def _op_append(vm: _PyTorchVM) -> bool:
    val = vm.stack.pop()
    target = vm.stack[-1]
    if not isinstance(target, list):
        raise TypeError("Malformed PyTorch checkpoint: APPEND target is not a list.")
    target.append(val)
    return True


def _op_appends(vm: _PyTorchVM) -> bool:
    items = vm.pop_to_mark()
    target = vm.stack[-1]
    if not isinstance(target, list):
        raise TypeError("Malformed PyTorch checkpoint: APPENDS target is not a list.")
    target.extend(items)
    return True


def _op_long1(vm: _PyTorchVM) -> bool:
    length = vm.read_exact(1)[0]
    vm.stack.append(int.from_bytes(vm.read_exact(length), "little", signed=True))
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
        vm.stack.append(_build_tensor_descriptor(vm, args))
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


# Protocol 2/4 byte opcodes used by PyTorch ZIP and legacy state_dict archives.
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
    0x5D: _op_empty_list,
    0x61: _op_append,
    0x62: _op_build,
    0x63: _op_global,
    0x65: _op_appends,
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
    0x8A: _op_long1,
    0x8C: _op_short_binunicode,
    0x95: _op_frame,
}


def _run_pytorch_stream(
    data: bytes,
    pos: int = 0,
) -> tuple[object, dict[str, tuple[np.dtype[np.generic], int]], int]:
    """Execute one PyTorch pickle bytecode stream statically without importing ``pickle``."""
    vm = _PyTorchVM(data=data, pos=pos)
    stopped = False
    while vm.pos < len(vm.data):
        opcode = vm.data[vm.pos]
        vm.pos += 1
        handler = _OPCODE_DISPATCH.get(opcode)
        if handler is None:
            raise ValueError(f"Unsupported opcode 0x{opcode:02x} in PyTorch checkpoint.")
        if not handler(vm):
            stopped = True
            break
    if not stopped or not vm.stack:
        raise ValueError("Truncated or empty PyTorch checkpoint bytecode stream.")
    return vm.stack[-1], vm.storages, vm.pos


def _validate_descriptor_state_dict(raw_obj: object, path: Path) -> dict[str, _TensorDescriptor]:
    """Verify a parsed state dict maps string keys solely to ``_TensorDescriptor`` values."""
    if not isinstance(raw_obj, dict):
        raise TypeError(f"PyTorch checkpoint did not yield a state dict: {path}")
    if not all(
        isinstance(key, str) and isinstance(val, _TensorDescriptor) for key, val in raw_obj.items()
    ):
        raise ValueError(f"PyTorch checkpoint contains non-tensor entries: {path}")
    return raw_obj


def load_pytorch_zip_tensors(path: Path) -> dict[str, np.ndarray]:
    """Read tensors from a PyTorch ZIP state-dict checkpoint without ``pickle``.

    Interprets ``data.pkl`` statically over a restricted opcode dispatch table
    allowing only ``collections.OrderedDict`` and
    ``torch._utils._rebuild_tensor_v2``, preventing arbitrary code execution.

    Args:
        path: Path to a PyTorch ZIP ``.pth`` checkpoint.

    Returns:
        Dictionary mapping parameter names to contiguous NumPy arrays.

    Raises:
        ValueError: If the archive is malformed or references any disallowed global.
    """
    with zipfile.ZipFile(path, "r") as archive:
        pkl_name = next((n for n in archive.namelist() if n.endswith("data.pkl")), None)
        if pkl_name is None:
            raise ValueError(f"PyTorch ZIP checkpoint missing data.pkl: {path}")
        prefix = pkl_name[: -len("data.pkl")]
        raw_obj, _storages, _end = _run_pytorch_stream(archive.read(pkl_name))
        descriptors = _validate_descriptor_state_dict(raw_obj, path)
        storage_bytes: dict[str, bytes] = {}
        result: dict[str, np.ndarray] = {}
        for name, desc in descriptors.items():
            if desc.storage_key not in storage_bytes:
                storage_bytes[desc.storage_key] = archive.read(f"{prefix}data/{desc.storage_key}")
            result[name] = _materialize_tensor(storage_bytes[desc.storage_key], desc)
        return result


def _read_legacy_storage_buffers(
    raw: bytes,
    pos: int,
    storage_keys: list[str],
    storages: dict[str, tuple[np.dtype[np.generic], int]],
    path: Path,
) -> dict[str, memoryview]:
    """Read length-prefixed sequential storage payloads from a legacy PyTorch archive."""
    view = memoryview(raw)
    storage_buffers: dict[str, memoryview] = {}
    for key in storage_keys:
        if key not in storages:
            raise ValueError(
                f"Storage key {key!r} missing from parsed tensor descriptors in {path}."
            )
        np_dtype, expected_numel = storages[key]
        if pos + _LEGACY_NUMEL_PREFIX_BYTES > len(raw):
            raise ValueError(f"Truncated legacy storage header for key {key!r} in {path}.")
        (stored_numel,) = struct.unpack_from("<q", raw, pos)
        pos += _LEGACY_NUMEL_PREFIX_BYTES
        if stored_numel != expected_numel:
            raise ValueError(
                f"Storage numel mismatch for key {key!r} in {path}: "
                f"header={stored_numel}, descriptor={expected_numel}."
            )
        nbytes = expected_numel * np_dtype.itemsize
        if pos + nbytes > len(raw):
            raise ValueError(f"Truncated legacy storage payload for key {key!r} in {path}.")
        storage_buffers[key] = view[pos : pos + nbytes]
        pos += nbytes
    if pos != len(raw):
        raise ValueError(
            f"Trailing bytes after PyTorch legacy storages in {path}: {len(raw) - pos} bytes."
        )
    return storage_buffers


def load_pytorch_legacy_tensors(path: Path) -> dict[str, np.ndarray]:
    """Read tensors from a PyTorch legacy non-ZIP state-dict checkpoint without ``pickle``.

    Follows the 5-stream multi-pickle layout and length-prefixed raw storage tail
    of ``torch.serialization._legacy_load`` (magic number, protocol version 1001,
    system info, state dict, storage-key list, and raw storages), interpreting
    each stream statically over the same restricted opcode dispatch table used
    by :func:`load_pytorch_zip_tensors`.

    Args:
        path: Path to a PyTorch legacy non-ZIP ``.pth`` checkpoint.

    Returns:
        Dictionary mapping parameter names to contiguous NumPy arrays.

    Raises:
        ValueError: If the container header, streams, storage layout, or globals
            are invalid or disallowed.
    """
    raw = path.read_bytes()
    magic, _, pos = _run_pytorch_stream(raw, 0)
    if magic != _PYTORCH_LEGACY_MAGIC_NUMBER:
        raise ValueError(f"Invalid PyTorch legacy magic number in {path}: {magic!r}")
    protocol_version, _, pos = _run_pytorch_stream(raw, pos)
    if protocol_version != _PYTORCH_LEGACY_PROTOCOL_VERSION:
        raise ValueError(
            f"Unsupported PyTorch legacy protocol version in {path}: {protocol_version!r}"
        )
    sys_info, _, pos = _run_pytorch_stream(raw, pos)
    if (
        not isinstance(sys_info, dict)
        or sys_info.get("little_endian") is not True
        or sys_info.get("protocol_version") != _PYTORCH_LEGACY_PROTOCOL_VERSION
    ):
        raise ValueError(f"Unsupported PyTorch legacy system metadata in {path}: {sys_info!r}")

    raw_state_dict, storages, pos = _run_pytorch_stream(raw, pos)
    descriptors = _validate_descriptor_state_dict(raw_state_dict, path)

    storage_keys, _, pos = _run_pytorch_stream(raw, pos)
    if not isinstance(storage_keys, list) or not all(isinstance(k, str) for k in storage_keys):
        raise ValueError(f"Malformed PyTorch legacy storage key list in {path}.")

    storage_buffers = _read_legacy_storage_buffers(raw, pos, storage_keys, storages, path)
    return {
        name: _materialize_tensor(storage_buffers[desc.storage_key], desc)
        for name, desc in descriptors.items()
    }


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
    if spec.format == "pytorch_legacy":
        return load_pytorch_legacy_tensors(resolved)
    return load_pytorch_zip_tensors(resolved)
