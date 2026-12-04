"""Play endgames out in the raw index space (agents against declared defenders)."""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from gnn_chess.endgames.exact import EndgameAgent, defender_probabilities
from gnn_chess.endgames.geometry import HALF, RAW_SIZE, uci_key
from gnn_chess.endgames.movegen import DRAW_TERMINAL, EXT_KQK, EXT_KRK, INTERNAL, Edges
from gnn_chess.endgames.solve import Table, edges_for


@dataclass(frozen=True)
class Arena:
    """Rules and tables for every material, with per-position edge pointers."""

    tables: Mapping[str, Table]
    white: Mapping[str, tuple[Edges, np.ndarray]]
    black: Mapping[str, tuple[Edges, np.ndarray]]
    probs: Mapping[tuple[str, str], np.ndarray]

    @classmethod
    def build(cls, tables: Mapping[str, Table]) -> Arena:
        white, black, probs = {}, {}, {}
        for material, table in tables.items():
            w, b = edges_for(material)
            white[material] = (w, w.pointers(RAW_SIZE))
            black[material] = (b, b.pointers(RAW_SIZE))
            for policy in ("tablebase_optimal", "uniform"):
                probs[(material, policy)] = defender_probabilities(table, b, policy)
        return cls(tables, white, black, probs)


@dataclass(frozen=True)
class GameResult:
    result: str  # "win", "draw" or "unfinished"
    white_moves: int
    promoted_to: str | None


def _apply_white(
    arena: Arena, material: str, raw: int, move: tuple[int, int, int]
) -> tuple[str, int, int]:
    """Return ``(material, raw, kind)`` after a White move (validated against the rules)."""
    edges, ptr = arena.white[material]
    key = int(uci_key(np.asarray(move[0]), np.asarray(move[1]), move[2]))
    lo, hi = int(ptr[raw]), int(ptr[raw + 1])
    hits = np.flatnonzero(edges.key[lo:hi] == key)
    if hits.size != 1:
        raise ValueError(f"illegal White move {move} in {material} index {raw}")
    j = lo + int(hits[0])
    kind = int(edges.kind[j])
    if kind == EXT_KQK:
        return "KQK", int(edges.dst[j]), INTERNAL
    if kind == EXT_KRK:
        return "KRK", int(edges.dst[j]), INTERNAL
    return material, int(edges.dst[j]), kind


def play(
    arena: Arena,
    agents: Mapping[str, EndgameAgent],
    material: str,
    raw: int,
    *,
    defender: str,
    rng: random.Random,
    max_moves: int = 100,
) -> GameResult:
    """Play from a White-to-move position until mate, draw or ``max_moves`` White moves."""
    promoted: str | None = None
    for move_number in range(1, max_moves + 1):
        _, ptr = arena.white[material]
        if ptr[raw] == ptr[raw + 1]:
            return GameResult("draw", move_number - 1, promoted)  # White stalemated
        start_material = material
        material, raw, kind = _apply_white(arena, material, raw, agents[material].choose(raw))
        if material != start_material:
            promoted = material
        if kind == DRAW_TERMINAL:
            return GameResult("draw", move_number, promoted)
        b_edges, b_ptr = arena.black[material]
        lo, hi = int(b_ptr[raw]), int(b_ptr[raw + 1])
        if lo == hi:
            mated = arena.tables[material].wdl[raw] == 1
            return GameResult("win" if mated else "draw", move_number, promoted)
        weights = arena.probs[(material, defender)][lo:hi]
        choice = lo + rng.choices(range(hi - lo), weights=weights.tolist())[0]
        if int(b_edges.kind[choice]) == DRAW_TERMINAL:
            return GameResult("draw", move_number, promoted)
        raw = int(b_edges.dst[choice])
        if raw >= HALF:
            raise RuntimeError("Black reply must give a White-to-move position")
    return GameResult("unfinished", max_moves, promoted)
