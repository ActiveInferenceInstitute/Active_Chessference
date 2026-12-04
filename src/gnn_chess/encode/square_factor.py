"""Square-factor position encoding (spec §4.1): 64 x 13-valued squares + auxiliaries."""

from __future__ import annotations

from gnn_chess.oracle.board import (
    BLACK,
    FILES,
    WHITE,
    Position,
    clean_castling_rights,
    square_name,
)

SQUARE_VALUES: tuple[str, ...] = (
    "empty",
    "wP",
    "wN",
    "wB",
    "wR",
    "wQ",
    "wK",
    "bP",
    "bN",
    "bB",
    "bR",
    "bQ",
    "bK",
)
SQUARES: tuple[str, ...] = tuple(square_name(sq) for sq in range(64))
SIDE_VALUES: tuple[str, ...] = ("white", "black")
CASTLING_SIZE = 16  # bitmask K=1, Q=2, k=4, q=8
EP_VALUES: tuple[str, ...] = ("none", *FILES)
CLOCK_BINS = 11  # halfmove clock // 10, capped at 10 (100+ = fifty-move claimable)

#: Factor name -> cardinality, in declaration order s_f0 .. s_f67.
FACTOR_SIZES: tuple[tuple[str, int], ...] = (
    *((f"sq_{name}", len(SQUARE_VALUES)) for name in SQUARES),
    ("side_to_move", len(SIDE_VALUES)),
    ("castling_rights", CASTLING_SIZE),
    ("en_passant_file", len(EP_VALUES)),
    ("halfmove_clock_bin", CLOCK_BINS),
)


def encode(position: Position) -> tuple[int, ...]:
    """Factor indices of a position (the ep file uses the raw FEN convention)."""
    ep = position.ep_square
    clock = min(position.halfmove_clock // 10, CLOCK_BINS - 1)
    return (
        *position.board,
        position.turn,
        position.castling,
        0 if ep < 0 else (ep & 7) + 1,
        clock,
    )


def decode(indices: tuple[int, ...]) -> Position:
    """Inverse of :func:`encode` up to the binned clock (lower bin edge)."""
    if len(indices) != len(FACTOR_SIZES):
        raise ValueError(f"expected {len(FACTOR_SIZES)} factor indices")
    for (name, size), value in zip(FACTOR_SIZES, indices, strict=True):
        if not 0 <= value < size:
            raise ValueError(f"{name}={value} outside 0..{size - 1}")
    board = tuple(indices[:64])
    turn, rights, ep_file, clock = indices[64:]
    if turn not in (WHITE, BLACK):
        raise ValueError("invalid side to move")
    ep = -1 if ep_file == 0 else (ep_file - 1) + (40 if turn == WHITE else 16)
    return Position(board, turn, clean_castling_rights(board, rights), ep, clock * 10, 1)
