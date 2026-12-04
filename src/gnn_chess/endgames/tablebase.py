"""Tablebase sidecars: canonical arrays, digests, statistics and source hashing."""

from __future__ import annotations

import hashlib
from importlib import resources
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gnn_chess.endgames.geometry import HALF
from gnn_chess.endgames.solve import SYMMETRY_NAMES, Table, canonical_indices, expand
from gnn_chess.gnn import sidecar

SCHEMA = "gnn-chess-endgame-tablebase/v1"
ENDGAME_SOURCES = ("geometry.py", "movegen.py", "solve.py")
#: material -> (model name, family, file stem)
MODELS: dict[str, tuple[str, str]] = {
    "KPK": ("endgame_kpk_m2", "M2"),
    "KRK": ("endgame_krk_m3", "M3"),
    "KQK": ("endgame_kqk_m4", "M4"),
}
#: Literature values (longest mate with White to move): KQK 10, KRK 16 moves.
GOLDEN_MAX_DTM_WHITE_PLIES = {"KQK": 19, "KRK": 31}


def sidecar_name(material: str) -> str:
    return f"{MODELS[material][0]}.sidecar"


def endgames_hash() -> str:
    """SHA-256 over the endgame rule and solver sources (GCH-ENC-002)."""
    digest = hashlib.sha256()
    package = resources.files("gnn_chess.endgames")
    for name in ENDGAME_SOURCES:
        digest.update(name.encode())
        digest.update(package.joinpath(name).read_bytes())
    return "sha256:" + digest.hexdigest()


def encode(table: Table) -> bytes:
    """Canonical arrays of a solved table as deterministic sidecar bytes."""
    index = canonical_indices(table.material, table.legal)
    arrays: dict[str, NDArray[Any]] = {
        "index": index.astype(np.uint32),
        "wdl": table.wdl[index].astype(np.int8),
        "dtm": table.dtm[index].astype(np.int16),
        "moves": table.white_moves[index].astype(np.uint8),
    }
    meta = {
        "schema": SCHEMA,
        "material": table.material,
        "symmetry": SYMMETRY_NAMES[table.material],
        "raw_index": "((stm*64+wk)*64+bk)*64+x",
        "wdl": "white side: 1 win, 0 draw",
        "dtm_units": "plies",
        "moves": "legal-move count of the side to move",
    }
    return sidecar.encode(arrays, meta)


def read_sidecar(material: str, expected_sha256: str) -> dict[str, NDArray[Any]]:
    """Read and verify a packaged sidecar."""
    content = resources.files("gnn_chess.models").joinpath(sidecar_name(material)).read_bytes()
    arrays, meta = sidecar.read(content, expected_sha256)
    if meta.get("schema") != SCHEMA or meta.get("material") != material:
        raise sidecar.SidecarError(f"{sidecar_name(material)}: unexpected schema or material")
    return arrays


def packaged_digest(material: str) -> str:
    content = resources.files("gnn_chess.models").joinpath(sidecar_name(material)).read_bytes()
    return sidecar.digest(content)


def table_from_arrays(material: str, arrays: dict[str, NDArray[Any]]) -> Table:
    index = arrays["index"].astype(np.int64)
    if index.size and np.any(np.diff(index) <= 0):
        raise sidecar.SidecarError("sidecar index must be strictly increasing")
    return expand(material, index, arrays["wdl"], arrays["dtm"], arrays["moves"].astype(np.int16))


def statistics(arrays: dict[str, NDArray[Any]]) -> dict[str, int]:
    """Counts that the GNN document records (computed from the canonical arrays)."""
    index = arrays["index"].astype(np.int64)
    wdl, dtm, moves = arrays["wdl"], arrays["dtm"].astype(np.int64), arrays["moves"]
    white = index < HALF
    out = {"canonical_positions": int(index.size)}
    for mask, name in ((white, "white"), (~white, "black")):
        out[f"{name}_to_move"] = int(mask.sum())
        out[f"{name}_wins"] = int((wdl[mask] == 1).sum())
        out[f"{name}_draws"] = int((wdl[mask] == 0).sum())
        out[f"max_dtm_{name}_plies"] = int(dtm[mask].max())
    out["white_nonterminal"] = int((white & (moves > 0)).sum())
    out["max_white_moves"] = int(moves[white].max())
    return out


def horizon(stats: dict[str, int]) -> int:
    """Planning horizon in agent moves: longest White-to-move mate + 2."""
    return (stats["max_dtm_white_plies"] + 1) // 2 + 2
