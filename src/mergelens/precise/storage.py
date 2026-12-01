"""Read contiguous, bounded byte ranges from validated local safetensors."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors import safe_open

from mergelens.compare.loader import ModelHandle

DTYPES = {
    "F16": "<f2",
    "BF16": "<u2",
    "F32": "<f4",
    "F64": "<f8",
    "I8": "i1",
    "I16": "<i2",
    "I32": "<i4",
    "I64": "<i8",
    "U8": "u1",
    "U16": "<u2",
    "U32": "<u4",
    "U64": "<u8",
    "BOOL": "?",
}
FLOATS = {"F16", "BF16", "F32", "F64"}


@dataclass(frozen=True)
class Tensor:
    path: Path
    offset: int
    end: int
    shape: tuple[int, ...]
    dtype: str

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    def info(self) -> dict:
        return {"shape": list(self.shape), "dtype": self.dtype, "elements": self.size}

    def read(self, start: int, stop: int) -> np.ndarray:
        dtype = np.dtype(DTYPES[self.dtype])
        if not 0 <= start <= stop <= self.size:
            raise ValueError("Tensor read exceeds its shape")
        with self.path.open("rb") as stream:
            stream.seek(self.offset + start * dtype.itemsize)
            data = stream.read((stop - start) * dtype.itemsize)
        if len(data) != (stop - start) * dtype.itemsize:
            raise OSError(f"Short read from {self.path}; checkpoint changed during inspection")
        values = np.frombuffer(data, dtype=dtype)
        if self.dtype == "BF16":
            return (values.astype("<u4") << 16).view("<f4")
        return values


class Checkpoint:
    """Header index and random-access tensor readers. Inputs must remain immutable."""

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        if self.path.is_dir() and any(self.path.glob("*.safetensors")):
            handle = ModelHandle(str(self.path))
            files = handle.shard_files
        elif self.path.is_file() and self.path.suffix == ".safetensors":
            with safe_open(self.path, framework="pt", device="cpu"):
                pass  # Validate offsets, shapes, dtypes and lengths before seeking.
            files = (self.path,)
        else:
            raise ValueError(f"Expected local safetensors weights or checkpoint directory: {path}")
        self.tensors: dict[str, Tensor] = {}
        for file in files:
            with file.open("rb") as f:
                length = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(length))
            for name, entry in header.items():
                if name == "__metadata__":
                    continue
                lo, hi = entry["data_offsets"]
                self.tensors[name] = Tensor(
                    file, 8 + length + lo, 8 + length + hi, tuple(entry["shape"]), entry["dtype"]
                )

    def identity(self, chunk: int) -> dict:
        # Hash a framed sequence; independent of serialization order/file boundaries.
        digest = hashlib.sha256(b"mergelens-weight-content-v1\0")
        for name, tensor in sorted(self.tensors.items()):
            metadata = json.dumps(
                [name, tensor.dtype, tensor.shape], ensure_ascii=True, separators=(",", ":")
            ).encode("ascii")
            digest.update(len(metadata).to_bytes(8, "big"))
            digest.update(metadata)
            digest.update((tensor.end - tensor.offset).to_bytes(8, "big"))
            with tensor.path.open("rb") as stream:
                stream.seek(tensor.offset)
                remaining = tensor.end - tensor.offset
                while remaining:
                    data = stream.read(min(remaining, chunk * 8))
                    if not data:
                        raise OSError("Short read while hashing checkpoint")
                    digest.update(data)
                    remaining -= len(data)
        return {
            "path": str(self.path),
            "weight_content_sha256": digest.hexdigest(),
            "tensor_count": len(self.tensors),
        }
