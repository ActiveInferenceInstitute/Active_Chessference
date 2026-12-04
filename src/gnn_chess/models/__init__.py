"""Packaged GNN models and their SHA-256 manifest.

``load(name)`` reads the packaged bytes, checks them against ``manifest.json``
and parses them with the pinned upstream parser. A digest mismatch is an error:
the shipped model must be the reviewed one.
"""

from __future__ import annotations

import hashlib
import json
from functools import cache
from importlib import resources
from typing import Any

from gnn_chess.gnn.spec import GNNSpec, GNNSpecError, parse_gnn

MANIFEST = "manifest.json"
MANIFEST_SCHEMA = "gnn-chess-model-manifest/v1"


def manifest() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        resources.files(__name__).joinpath(MANIFEST).read_text(encoding="utf-8")
    )
    if data.get("schema") != MANIFEST_SCHEMA:
        raise GNNSpecError("unexpected model manifest schema")
    return data


def model_names() -> tuple[str, ...]:
    return tuple(manifest()["models"])


def model_bytes(name: str) -> bytes:
    entry = manifest()["models"].get(name)
    if entry is None:
        raise KeyError(f"unknown model {name!r}; known: {model_names()}")
    content = resources.files(__name__).joinpath(entry["file"]).read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != entry["sha256"]:
        raise GNNSpecError(f"{entry['file']}: SHA-256 {digest} != manifest {entry['sha256']}")
    return content


@cache
def load(name: str) -> GNNSpec:
    """Parse a packaged model with the verified upstream parser."""
    entry = manifest()["models"][name]
    return parse_gnn(model_bytes(name), path=f"gnn_chess/models/{entry['file']}")
