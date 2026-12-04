"""Perft: count leaf nodes of the legal move tree (GCH-VAL-001)."""

from __future__ import annotations

from gnn_chess.oracle.board import Position, legal_moves, push

#: Reference node counts (Chess Programming Wiki perft results). Tests
#: re-validate them against an independent oracle; they are not trusted alone.
REFERENCE_PERFT: dict[str, tuple[str, tuple[int, ...]]] = {
    "initial": (
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        (20, 400, 8902, 197281),
    ),
    "kiwipete": (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        (48, 2039, 97862),
    ),
    "position3": ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", (14, 191, 2812, 43238)),
    "position4": (
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        (6, 264, 9467),
    ),
    "position5": (
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        (44, 1486, 62379),
    ),
    "position6": (
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        (46, 2079, 89890),
    ),
}


def perft(position: Position, depth: int) -> int:
    """Count legal move sequences of length ``depth`` (bulk-counted at depth 1)."""
    if depth < 0:
        raise ValueError("depth must be non-negative")
    if depth == 0:
        return 1
    moves = legal_moves(position)
    if depth == 1:
        return len(moves)
    return sum(perft(push(position, move), depth - 1) for move in moves)


def divide(position: Position, depth: int) -> dict[str, int]:
    """Per-root-move perft counts, keyed by UCI (for debugging mismatches)."""
    if depth < 1:
        raise ValueError("divide needs depth >= 1")
    return {m.uci(): perft(push(position, m), depth - 1) for m in legal_moves(position)}
