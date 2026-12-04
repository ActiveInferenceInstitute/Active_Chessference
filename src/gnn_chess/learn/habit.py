"""Dirichlet habit learning over opening moves (SPEC §17.1, M12).

For every opening position (FEN without move counters) the habit over its legal
moves has a symmetric Dirichlet prior with concentration ``alpha``; the
posterior mean after counts ``n`` is ``(alpha + n_a) / (K alpha + N)``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from gnn_chess.oracle.board import Move, Position, legal_moves, push, to_fen


def position_key(position: Position) -> str:
    return " ".join(to_fen(position).split()[:4])


def opening_counts(
    games: Iterable[tuple[Position, list[Move]]], plies: int, *, side: int | None = None
) -> dict[str, Counter[str]]:
    counts: dict[str, Counter[str]] = {}
    for start, moves in games:
        position = start
        for ply, move in enumerate(moves[:plies]):
            if move not in legal_moves(position):
                raise ValueError(f"illegal move {move.uci()} at ply {ply}")
            if side is None or position.turn == side:
                counts.setdefault(position_key(position), Counter())[move.uci()] += 1
            position = push(position, move)
    return counts


def dirichlet_posterior(counts: Counter[str], legal: list[str], alpha: float) -> dict[str, float]:
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    unknown = set(counts) - set(legal)
    if unknown:
        raise ValueError(f"counts include moves that are not legal: {sorted(unknown)}")
    total = sum(counts.values()) + alpha * len(legal)
    return {move: (alpha + counts.get(move, 0)) / total for move in legal}


def learn_habits(
    games: Iterable[tuple[Position, list[Move]]],
    *,
    plies: int,
    alpha: float,
    side: int | None = None,
) -> dict[str, dict[str, float]]:
    """Posterior-mean habit table ``{position key: {uci: probability}}``."""
    games = list(games)
    counts = opening_counts(games, plies, side=side)
    positions: dict[str, Position] = {}
    for start, moves in games:
        position = start
        for move in moves[:plies]:
            positions.setdefault(position_key(position), position)
            position = push(position, move)
    table = {}
    for key, observed in sorted(counts.items()):
        legal = [m.uci() for m in legal_moves(positions[key])]
        table[key] = dirichlet_posterior(observed, legal, alpha)
    return table
