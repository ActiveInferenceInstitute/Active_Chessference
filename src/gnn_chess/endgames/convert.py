"""Conversions between endgame raw indices and full-oracle positions."""

from __future__ import annotations

from gnn_chess.endgames.geometry import HALF
from gnn_chess.oracle.board import BLACK, KING, PAWN, QUEEN, ROOK, WHITE, Position, piece_code

PIECE = {"KQK": QUEEN, "KRK": ROOK, "KPK": PAWN}


def to_position(material: str, index: int) -> Position:
    """The full-oracle position of a raw endgame index (no castling, no ep)."""
    index = int(index)
    stm = index >= HALF
    wk, bk, x = (index >> 12) & 63, (index >> 6) & 63, index & 63
    board = [0] * 64
    board[wk] = piece_code(WHITE, KING)
    board[bk] = piece_code(BLACK, KING)
    board[x] = piece_code(WHITE, PIECE[material])
    return Position(tuple(board), BLACK if stm else WHITE, 0, -1, 0, 1)


def from_position(position: Position) -> tuple[str, int]:
    """``(material, raw index)`` of a K+X vs K position (raises otherwise)."""
    pieces = {sq: code for sq, code in enumerate(position.board) if code}
    if len(pieces) != 3:
        raise ValueError("not a three-piece position")
    wk = position.board.index(piece_code(WHITE, KING))
    bk = position.board.index(piece_code(BLACK, KING))
    extra = [(sq, code) for sq, code in pieces.items() if sq not in (wk, bk)]
    sq, code = extra[0]
    for material, kind in PIECE.items():
        if code == piece_code(WHITE, kind):
            stm = 1 if position.turn == BLACK else 0
            return material, ((stm * 64 + wk) * 64 + bk) * 64 + sq
    raise ValueError("the extra piece must be a white queen, rook or pawn")
