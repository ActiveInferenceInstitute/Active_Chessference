"""The fixed opening suite: standard lines given in SAN, validated by the oracle.

Every line ends with White to move. Each pairing plays every opening once with
each colour, so a deterministic pair of agents yields 16 distinct games.
"""

from __future__ import annotations

from dataclasses import dataclass

from gnn_chess.oracle.board import Position, push, starting_position, to_fen
from gnn_chess.oracle.notation import parse_san

OPENING_LINES: tuple[tuple[str, str], ...] = (
    ("Italian Game", "e4 e5 Nf3 Nc6 Bc4 Bc5"),
    ("Ruy Lopez", "e4 e5 Nf3 Nc6 Bb5 a6"),
    ("Sicilian Najdorf", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6"),
    ("French Defence", "e4 e6 d4 d5 Nc3 Nf6"),
    ("Caro-Kann Defence", "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5"),
    ("Queen's Gambit Declined", "d4 d5 c4 e6 Nc3 Nf6"),
    ("King's Indian Defence", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6"),
    ("English Opening", "c4 e5 Nc3 Nf6 g3 d5"),
)


@dataclass(frozen=True)
class Opening:
    name: str
    san: str
    uci: tuple[str, ...]
    position: Position

    @property
    def fen(self) -> str:
        return to_fen(self.position)


def openings() -> tuple[Opening, ...]:
    """Parse and validate every line with the rules oracle."""
    out = []
    for name, line in OPENING_LINES:
        position = starting_position()
        moves = []
        for token in line.split():
            move = parse_san(position, token)
            moves.append(move.uci())
            position = push(position, move)
        if position.turn != 0:
            raise ValueError(f"{name} must end with White to move")
        out.append(Opening(name, line, tuple(moves), position))
    return tuple(out)
