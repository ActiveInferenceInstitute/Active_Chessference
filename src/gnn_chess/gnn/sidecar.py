"""Tier T-B sidecars: hashed, deterministic tensor files referenced from a GNN document.

A model's ``ChessBinding`` names its sidecar (``chess:sidecar=<file>``, stored
beside the document) and pins its SHA-256 (``chess:sidecar_sha256=<hex>``).
The format is deliberately simple so the bytes are a pure function of the
arrays (no zip timestamps, no compressor version): a magic line, one line of
canonical JSON describing the arrays, then each array's little-endian C-order
bytes in the declared order.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

MAGIC = b"GNN-CHESS-SIDECAR/1\n"
MAX_HEADER = 1 << 16


class SidecarError(ValueError):
    """A sidecar is missing, malformed or does not match its pinned digest."""


def encode(arrays: Mapping[str, NDArray[Any]], meta: Mapping[str, Any]) -> bytes:
    """Serialise arrays (in mapping order) and JSON-compatible metadata."""
    entries = []
    blobs = []
    offset = 0
    for name, array in arrays.items():
        data = np.ascontiguousarray(array)
        little = data.astype(data.dtype.newbyteorder("<"), copy=False)
        blob = little.tobytes(order="C")
        entries.append(
            {
                "name": name,
                "dtype": little.dtype.str,
                "shape": list(data.shape),
                "offset": offset,
                "nbytes": len(blob),
            }
        )
        blobs.append(blob)
        offset += len(blob)
    header = json.dumps(
        {"arrays": entries, "meta": dict(meta)}, sort_keys=True, separators=(",", ":")
    )
    return MAGIC + header.encode("utf-8") + b"\n" + b"".join(blobs)


def decode(content: bytes) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    if not content.startswith(MAGIC):
        raise SidecarError("not a gnn-chess sidecar (bad magic)")
    end = content.find(b"\n", len(MAGIC), len(MAGIC) + MAX_HEADER)
    if end < 0:
        raise SidecarError("sidecar header is missing or too long")
    header = json.loads(content[len(MAGIC) : end].decode("utf-8"))
    body = memoryview(content)[end + 1 :]
    arrays: dict[str, NDArray[Any]] = {}
    for entry in header["arrays"]:
        start, size = int(entry["offset"]), int(entry["nbytes"])
        if start + size > len(body):
            raise SidecarError(f"array {entry['name']} runs past the end of the sidecar")
        dtype = np.dtype(entry["dtype"])
        array = np.frombuffer(body[start : start + size], dtype=dtype)
        arrays[entry["name"]] = array.reshape(entry["shape"]).astype(dtype.newbyteorder("="))
    meta: dict[str, Any] = header["meta"]
    return arrays, meta


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def write(path: Path, arrays: Mapping[str, NDArray[Any]], meta: Mapping[str, Any]) -> str:
    """Write a sidecar and return its SHA-256 hex digest."""
    content = encode(arrays, meta)
    path.write_bytes(content)
    return digest(content)


def read(content: bytes, expected_sha256: str) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Verify the pinned digest, then decode."""
    actual = digest(content)
    if actual != expected_sha256:
        raise SidecarError(f"sidecar SHA-256 {actual} != pinned {expected_sha256}")
    return decode(content)
