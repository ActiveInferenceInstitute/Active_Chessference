"""Game corpora: split multi-game PGN text and turn games into move records."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gnn_chess.encode.features import features
from gnn_chess.oracle.board import WHITE, Move, Position, legal_moves, push
from gnn_chess.oracle.pgn import PGNGame, read_pgn

FloatArray = NDArray[np.float64]
MAX_GAMES = 100_000


def split_pgn(text: str) -> Iterator[str]:
    """Yield the text of each game in a multi-game PGN file."""
    chunk: list[str] = []
    in_movetext = False
    for line in text.lstrip("﻿").splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and in_movetext:
            if any(part.strip() for part in chunk):
                yield "\n".join(chunk) + "\n"
            chunk, in_movetext = [], False
        if stripped and not stripped.startswith("["):
            in_movetext = True
        chunk.append(line)
    if any(part.strip() for part in chunk):
        yield "\n".join(chunk) + "\n"


def read_games(text: str, *, limit: int = MAX_GAMES) -> list[PGNGame]:
    """Parse every game (mainlines only) in a PGN corpus; malformed games raise."""
    games = []
    for index, chunk in enumerate(split_pgn(text)):
        if index >= limit:
            break
        games.append(read_pgn(chunk))
    return games


def mainline(game: PGNGame) -> tuple[Position, list[Move]]:
    return game.start_position(), game.root.mainline_moves()


@dataclass(frozen=True)
class MoveRecord:
    """One observed move: mover-side feature rows of every legal move, and the choice."""

    game: int
    ply: int
    utilities: FloatArray  # [legal moves, features], signed for the mover
    chosen: int


def move_records(
    games: Iterable[tuple[Position, list[Move]]],
    *,
    side: int | None = None,
    max_plies: int | None = None,
) -> list[MoveRecord]:
    """Records for the moves of ``side`` (``None``: both sides)."""
    records: list[MoveRecord] = []
    for game_index, (start, moves) in enumerate(games):
        position = start
        for ply, move in enumerate(moves):
            if max_plies is not None and ply >= max_plies:
                break
            legal = legal_moves(position)
            if move not in legal:
                raise ValueError(f"game {game_index}: illegal move {move.uci()} at ply {ply}")
            if side is None or position.turn == side:
                sign = 1.0 if position.turn == WHITE else -1.0
                rows = np.stack([features(push(position, m)) for m in legal]) * sign
                records.append(MoveRecord(game_index, ply, rows, legal.index(move)))
            position = push(position, move)
    return records
