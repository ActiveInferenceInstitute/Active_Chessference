"""The rules-oracle protocol (spec §7.1) and the default implementation."""

from __future__ import annotations

import hashlib
from importlib import resources
from typing import Protocol, runtime_checkable

from gnn_chess.oracle.board import (
    Move,
    Position,
    from_fen,
    legal_moves,
    push,
    starting_position,
    to_fen,
)
from gnn_chess.oracle.game import Outcome, position_outcome
from gnn_chess.oracle.notation import parse_uci, san
from gnn_chess.oracle.perft import perft

ORACLE_NAME = "gnn_chess.oracle"
ORACLE_SOURCES = ("board.py", "game.py", "notation.py", "perft.py")


@runtime_checkable
class RulesOracle(Protocol):
    """Single source of truth for legality, move generation and termination."""

    name: str
    version: str

    def start(self, variant: str = "standard", fen: str | None = None) -> Position: ...
    def legal_moves(self, pos: Position) -> list[Move]: ...
    def push(self, pos: Position, mv: Move) -> Position: ...
    def result(self, pos: Position) -> Outcome | None: ...
    def fen(self, pos: Position, *, ep: str = "legal") -> str: ...
    def to_san(self, pos: Position, mv: Move) -> str: ...
    def parse_uci(self, pos: Position, s: str) -> Move: ...
    def perft(self, pos: Position, depth: int) -> int: ...


def oracle_hash() -> str:
    """SHA-256 over the oracle's rule sources (GCH-ENC-002)."""
    digest = hashlib.sha256()
    package = resources.files("gnn_chess.oracle")
    for name in ORACLE_SOURCES:
        digest.update(name.encode())
        digest.update(package.joinpath(name).read_bytes())
    return "sha256:" + digest.hexdigest()


class StandardOracle:
    """The package's own MIT-licensed standard-chess oracle."""

    name = ORACLE_NAME

    def __init__(self) -> None:
        from gnn_chess import __version__

        self.version = __version__

    @property
    def hash(self) -> str:
        return oracle_hash()

    def start(self, variant: str = "standard", fen: str | None = None) -> Position:
        if variant != "standard":
            raise ValueError(f"{self.name} supports only the standard variant, not {variant!r}")
        return from_fen(fen) if fen else starting_position()

    def legal_moves(self, pos: Position) -> list[Move]:
        return legal_moves(pos)

    def push(self, pos: Position, mv: Move) -> Position:
        if mv not in legal_moves(pos):
            raise ValueError(f"illegal move {mv.uci()}")
        return push(pos, mv)

    def result(self, pos: Position) -> Outcome | None:
        return position_outcome(pos)

    def fen(self, pos: Position, *, ep: str = "legal") -> str:
        return to_fen(pos, en_passant=ep)

    def to_san(self, pos: Position, mv: Move) -> str:
        return san(pos, mv)

    def parse_uci(self, pos: Position, s: str) -> Move:
        return parse_uci(pos, s)

    def perft(self, pos: Position, depth: int) -> int:
        return perft(pos, depth)


__all__ = ["ORACLE_NAME", "RulesOracle", "StandardOracle", "oracle_hash"]
