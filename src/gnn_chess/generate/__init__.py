"""Model generators: deterministic emitters for every generated GNN document."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from gnn_chess.generate import (
    cognition,
    endgames,
    full_board,
    hexapawn,
    kriegspiel,
    learning,
    minichess,
    perception,
)
from gnn_chess.variants.hexapawn import BLACK, WHITE


@dataclass(frozen=True)
class ModelEntry:
    name: str
    file: str
    family: str
    tier: str
    origin: str  # "generated" or "authored"
    emit: Callable[[], str] | None = None


MODELS: tuple[ModelEntry, ...] = (
    ModelEntry(
        "hexapawn_m0_white",
        "hexapawn_m0_white.gnn.md",
        "M0",
        "T-A",
        "generated",
        lambda: hexapawn.emit(WHITE),
    ),
    ModelEntry(
        "hexapawn_m0_black",
        "hexapawn_m0_black.gnn.md",
        "M0",
        "T-A",
        "generated",
        lambda: hexapawn.emit(BLACK),
    ),
    ModelEntry(
        "strategic_regime", "strategic_regime.gnn.md", "strategic_exemplar", "T-A", "authored"
    ),
    ModelEntry(
        "full_board_m5", "full_board_m5.gnn.md", "M5+M6", "T-C", "generated", full_board.emit
    ),
    ModelEntry(
        "kriegspiel_krk_m9", "kriegspiel_krk_m9.gnn.md", "M9", "T-C", "generated", kriegspiel.emit
    ),
    ModelEntry(
        "perception_m10", "perception_m10.gnn.md", "M10", "T-C", "generated", perception.emit
    ),
    ModelEntry(
        "endgame_kpk_m2",
        "endgame_kpk_m2.gnn.md",
        "M2",
        "T-B+T-C",
        "generated",
        lambda: endgames.emit("KPK"),
    ),
    ModelEntry(
        "endgame_krk_m3",
        "endgame_krk_m3.gnn.md",
        "M3",
        "T-B+T-C",
        "generated",
        lambda: endgames.emit("KRK"),
    ),
    ModelEntry(
        "endgame_kqk_m4",
        "endgame_kqk_m4.gnn.md",
        "M4",
        "T-B+T-C",
        "generated",
        lambda: endgames.emit("KQK"),
    ),
    ModelEntry(
        "minichess_gardner_m1",
        "minichess_gardner_m1.gnn.md",
        "M1",
        "T-C",
        "generated",
        minichess.emit,
    ),
    ModelEntry("learning_m12", "learning_m12.gnn.md", "M12", "T-A", "generated", learning.emit),
    ModelEntry(
        "eval_uncertainty_m7",
        "eval_uncertainty_m7.gnn.md",
        "M7",
        "T-A",
        "generated",
        cognition.emit_m7,
    ),
    ModelEntry(
        "hierarchical_m8", "hierarchical_m8.gnn.md", "M8", "T-A", "generated", cognition.emit_m8
    ),
    ModelEntry(
        "multiagent_m11", "multiagent_m11.gnn.md", "M11", "T-C", "generated", cognition.emit_m11
    ),
)


def models_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "models"


def build_manifest(directory: Path) -> dict[str, object]:
    models = {}
    for entry in MODELS:
        content = (directory / entry.file).read_bytes()
        models[entry.name] = {
            "file": entry.file,
            "family": entry.family,
            "tier": entry.tier,
            "origin": entry.origin,
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    return {"schema": "gnn-chess-model-manifest/v1", "models": models}


def _read(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.is_file() else None


def generate(directory: Path | None = None, *, check: bool = False) -> list[str]:
    """Write (or with ``check``, compare) every generated model and the manifest.

    Returns the files that differ from what the generators produce.
    """
    target = directory or models_dir()
    drift: list[str] = []
    for entry in MODELS:
        if entry.emit is None:
            continue
        text = entry.emit()
        path = target / entry.file
        if _read(path) != text:
            drift.append(entry.file)
            if not check:
                path.write_text(text, encoding="utf-8")
    manifest_text = json.dumps(build_manifest(target), indent=2, sort_keys=True) + "\n"
    manifest_path = target / "manifest.json"
    if _read(manifest_path) != manifest_text:
        drift.append("manifest.json")
        if not check:
            manifest_path.write_text(manifest_text, encoding="utf-8")
    return drift
