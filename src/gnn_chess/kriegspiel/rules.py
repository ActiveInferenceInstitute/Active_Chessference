"""KRK Kriegspiel rules: White king and rook against a Black king White cannot see.

Squares are ``a1 = 0`` … ``h8 = 63`` as in :mod:`gnn_chess.oracle.board`. The
functions here are the fast, material-specific form of the standard rules; the
tests check every one of them against the general rules oracle on random
positions (the oracle remains the single source of legality).

Referee conventions (a simplification of standard Kriegspiel umpiring for
this material; see ``docs/hidden_information.md``):

* White *attempts* a move that is possible on White's own view of the board
  (its king and rook only). If the move is illegal on the true board, the
  referee answers ``illegal`` and White tries again.
* A legal White move is played. The referee then announces checkmate,
  stalemate, or a check with its direction (``rank`` or ``file``); otherwise
  it says nothing.
* Black's move is announced only when it captures the rook (the game is then
  a draw by insufficient material). Black's illegal attempts are not modelled.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from gnn_chess.oracle.board import (
    KING_TARGETS,
    ROOK_RAYS,
    Move,
    Position,
    piece_code,
    square_name,
)

CAPTURED = 64  # rook square value once the rook has been taken


class Response(IntEnum):
    """Referee responses to a White attempt (the o_m0 modality)."""

    ILLEGAL = 0
    SILENT = 1
    CHECK_RANK = 2
    CHECK_FILE = 3
    CHECKMATE = 4
    STALEMATE = 5


class Announcement(IntEnum):
    """Referee announcement after Black's move (the o_m1 modality)."""

    SILENT = 0
    ROOK_CAPTURED = 1


RESPONSE_NAMES: tuple[str, ...] = tuple(r.name.lower() for r in Response)
ANNOUNCEMENT_NAMES: tuple[str, ...] = tuple(a.name.lower() for a in Announcement)


def chebyshev(a: int, b: int) -> int:
    return max(abs((a & 7) - (b & 7)), abs((a >> 3) - (b >> 3)))


@dataclass(frozen=True, slots=True, order=True)
class Attempt:
    """A White move attempt: ``piece`` is ``"K"`` or ``"R"``."""

    piece: str
    from_square: int
    to_square: int

    def uci(self) -> str:
        return square_name(self.from_square) + square_name(self.to_square)

    def move(self) -> Move:
        return Move(self.from_square, self.to_square)


def attempts(wk: int, wr: int) -> list[Attempt]:
    """Moves possible on White's own view of the board, sorted by UCI."""
    out = [Attempt("K", wk, t) for t in KING_TARGETS[wk] if t != wr]
    if wr != CAPTURED:
        for ray in ROOK_RAYS[wr]:
            for t in ray:
                if t == wk:
                    break
                out.append(Attempt("R", wr, t))
    out.sort(key=Attempt.uci)
    return out


def _between(a: int, b: int) -> list[int]:
    """Squares strictly between two squares on a shared rank or file."""
    if a & 7 == b & 7:
        step = 8 if b > a else -8
    elif a >> 3 == b >> 3:
        step = 1 if b > a else -1
    else:
        return []
    return list(range(a + step, b, step))


def rook_attacks(wr: int, target: int, blockers: tuple[int, ...]) -> bool:
    """Whether a rook on ``wr`` attacks ``target`` with the given blocking squares."""
    if wr in (CAPTURED, target):
        return False
    if wr & 7 != target & 7 and wr >> 3 != target >> 3:
        return False
    return not any(sq in blockers for sq in _between(wr, target))


def is_legal(attempt: Attempt, wk: int, wr: int, bk: int) -> bool:
    """Whether a White attempt is legal on the true board (White to move)."""
    t = attempt.to_square
    if t == bk:
        return False
    if attempt.piece == "K":
        return chebyshev(t, bk) > 1
    return bk not in _between(wr, t)


def black_moves(wk: int, wr: int, bk: int) -> list[int]:
    """Legal destination squares of the Black king (Black to move)."""
    out = []
    rook_defended = wr != CAPTURED and chebyshev(wr, wk) <= 1
    for t in KING_TARGETS[bk]:
        if chebyshev(t, wk) <= 1:
            continue
        if t == wr:
            if not rook_defended:
                out.append(t)
            continue
        # The king's own square is vacated, so the rook x-rays through it.
        if rook_attacks(wr, t, (wk,)):
            continue
        out.append(t)
    return out


def black_in_check(wk: int, wr: int, bk: int) -> bool:
    return rook_attacks(wr, bk, (wk,))


def respond(attempt: Attempt, wk: int, wr: int, bk: int) -> Response:
    """Referee response to an attempt when the Black king stands on ``bk``."""
    if not is_legal(attempt, wk, wr, bk):
        return Response.ILLEGAL
    nwk, nwr = (attempt.to_square, wr) if attempt.piece == "K" else (wk, attempt.to_square)
    check = black_in_check(nwk, nwr, bk)
    if not black_moves(nwk, nwr, bk):
        return Response.CHECKMATE if check else Response.STALEMATE
    if not check:
        return Response.SILENT
    return Response.CHECK_RANK if nwr >> 3 == bk >> 3 else Response.CHECK_FILE


def apply(attempt: Attempt, wk: int, wr: int) -> tuple[int, int]:
    """White's pieces after a legal attempt."""
    if attempt.piece == "K":
        return attempt.to_square, wr
    return wk, attempt.to_square


def white_to_move_valid(wk: int, wr: int, bk: int) -> bool:
    """Distinct squares, kings apart and Black not in check (White to move)."""
    squares = {wk, bk} | ({wr} if wr != CAPTURED else set())
    if len(squares) != (3 if wr != CAPTURED else 2):
        return False
    return chebyshev(wk, bk) > 1 and not black_in_check(wk, wr, bk)


def to_position(wk: int, wr: int, bk: int, white_to_move: bool = True) -> Position:
    """The full-information oracle position (for differential checks)."""
    board = [0] * 64
    board[wk] = piece_code(0, 6)
    board[bk] = piece_code(1, 6)
    if wr != CAPTURED:
        board[wr] = piece_code(0, 4)
    return Position(tuple(board), 0 if white_to_move else 1, 0, -1, 0, 1)
