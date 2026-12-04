"""Baseline and synthetic opponents (spec §18.4) behind one agent protocol."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from gnn_chess.aif.opponent import OpponentTypes
from gnn_chess.encode.features import features
from gnn_chess.oracle.board import PIECE_VALUES, WHITE, Move, Position, kind_of, legal_moves, push
from gnn_chess.oracle.game import Game


class ChessAgent(Protocol):
    name: str

    def reset(self) -> None: ...
    def select_move(self, game: Game) -> Move: ...
    def observe(self, before: Position, move: Move, ply: int = -1) -> object: ...


@dataclass
class RandomAgent:
    """Uniform random legal mover (seeded)."""

    seed: int = 0
    name: str = "random"
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._rng = random.Random(self.seed)

    def select_move(self, game: Game) -> Move:
        return self._rng.choice(game.legal_moves())

    def observe(self, before: Position, move: Move, ply: int = -1) -> None:
        return None


def material(position: Position, color: int) -> float:
    sign = {True: 1.0, False: -1.0}
    return sum(
        sign[((code - 1) // 6 == 0) == (color == WHITE)] * PIECE_VALUES[kind_of(code)]
        for code in position.board
        if code
    )


@dataclass
class GreedyMaterialAgent:
    """One-ply material maximiser; ties broken by a seeded shuffle."""

    seed: int = 0
    name: str = "greedy-material"
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._rng = random.Random(self.seed)

    def select_move(self, game: Game) -> Move:
        color = game.turn
        moves = game.legal_moves()
        self._rng.shuffle(moves)
        return max(moves, key=lambda m: material(push(game.position, m), color))

    def observe(self, before: Position, move: Move, ply: int = -1) -> None:
        return None


@dataclass
class TypedOpponent:
    """Samples moves from one opponent type of the GNN model (known ground truth)."""

    types: OpponentTypes
    type_index: int
    seed: int = 0
    name: str = ""
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.name:
            self.name = f"typed:{self.types.names[self.type_index]}"
        self.reset()

    def reset(self) -> None:
        self._rng = random.Random(self.seed)

    def select_move(self, game: Game) -> Move:
        moves = game.legal_moves()
        feats = np.stack([features(push(game.position, m)) for m in moves])
        probs = self.types.likelihood(feats, game.turn)[self.type_index]
        return self._rng.choices(moves, weights=probs.tolist())[0]

    def observe(self, before: Position, move: Move, ply: int = -1) -> None:
        return None


__all__ = ["ChessAgent", "GreedyMaterialAgent", "RandomAgent", "TypedOpponent", "legal_moves"]
