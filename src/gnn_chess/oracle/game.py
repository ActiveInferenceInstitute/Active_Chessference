"""Game records: move history, repetition counting and outcome adjudication."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import NamedTuple

from gnn_chess.oracle.board import (
    BLACK,
    WHITE,
    Move,
    Position,
    has_legal_move,
    in_check,
    is_insufficient_material,
    legal_moves,
    push,
    starting_position,
    transposition_key,
)

CHECKMATE = "checkmate"
STALEMATE = "stalemate"
INSUFFICIENT_MATERIAL = "insufficient_material"
SEVENTYFIVE_MOVES = "seventyfive_moves"
FIVEFOLD_REPETITION = "fivefold_repetition"
FIFTY_MOVES = "fifty_moves"
THREEFOLD_REPETITION = "threefold_repetition"


class Outcome(NamedTuple):
    """How a game ended; ``winner`` is ``WHITE``, ``BLACK`` or ``None`` for a draw."""

    termination: str
    winner: int | None

    def result(self) -> str:
        if self.winner is None:
            return "1/2-1/2"
        return "1-0" if self.winner == WHITE else "0-1"


def position_outcome(position: Position) -> Outcome | None:
    """Outcome decidable from the position alone (no history, no claims)."""
    if not has_legal_move(position):
        if in_check(position):
            return Outcome(CHECKMATE, 1 - position.turn)
        return Outcome(STALEMATE, None)
    if is_insufficient_material(position):
        return Outcome(INSUFFICIENT_MATERIAL, None)
    if position.halfmove_clock >= 150:
        return Outcome(SEVENTYFIVE_MOVES, None)
    return None


@dataclass(slots=True)
class Game:
    """A sequence of positions joined by legal moves."""

    positions: list[Position] = field(default_factory=lambda: [starting_position()])
    moves: list[Move] = field(default_factory=list)
    _keys: Counter[tuple[tuple[int, ...], int, int, int]] = field(default_factory=Counter)

    def __post_init__(self) -> None:
        if not self._keys:
            for position in self.positions:
                self._keys[transposition_key(position)] += 1

    @classmethod
    def from_position(cls, position: Position) -> Game:
        return cls(positions=[position])

    @property
    def position(self) -> Position:
        return self.positions[-1]

    @property
    def turn(self) -> int:
        return self.position.turn

    def legal_moves(self) -> list[Move]:
        return legal_moves(self.position)

    def push(self, move: Move) -> Position:
        """Apply a legal move; illegal moves raise ``ValueError`` (GCH-PLAN-001)."""
        if move not in legal_moves(self.position):
            raise ValueError(f"illegal move {move.uci()} in {self.position}")
        nxt = push(self.position, move)
        self.positions.append(nxt)
        self.moves.append(move)
        self._keys[transposition_key(nxt)] += 1
        return nxt

    def repetition_count(self) -> int:
        """Occurrences of the current position in the game (including now)."""
        return self._keys[transposition_key(self.position)]

    def is_repetition(self, count: int = 3) -> bool:
        return self.repetition_count() >= count

    def outcome(self, *, claim_draws: bool = False) -> Outcome | None:
        """Adjudicate the game.

        Automatic terminations follow FIDE: checkmate, stalemate, insufficient
        material, the seventy-five-move rule and fivefold repetition. With
        ``claim_draws`` the fifty-move rule and threefold repetition also end
        the game (the ``oracle_adjudicated`` history policy).
        """
        result = position_outcome(self.position)
        if result is not None:
            return result
        if self.is_repetition(5):
            return Outcome(FIVEFOLD_REPETITION, None)
        if claim_draws:
            if self.position.halfmove_clock >= 100:
                return Outcome(FIFTY_MOVES, None)
            if self.is_repetition(3):
                return Outcome(THREEFOLD_REPETITION, None)
        return None

    def ply(self) -> int:
        return len(self.moves)


__all__ = [
    "BLACK",
    "CHECKMATE",
    "FIFTY_MOVES",
    "FIVEFOLD_REPETITION",
    "INSUFFICIENT_MATERIAL",
    "SEVENTYFIVE_MOVES",
    "STALEMATE",
    "THREEFOLD_REPETITION",
    "WHITE",
    "Game",
    "Outcome",
    "position_outcome",
]
