"""Standard Algebraic Notation (SAN) and UCI parsing for the rules oracle."""

from __future__ import annotations

from gnn_chess.oracle.board import (
    KING,
    PAWN,
    PIECE_LETTERS,
    Move,
    Position,
    has_legal_move,
    in_check,
    is_capture,
    kind_of,
    legal_moves,
    push,
    square_name,
)


def san(position: Position, move: Move, *, legal: list[Move] | None = None) -> str:
    """Return the SAN of a legal ``move`` (with ``+``/``#`` suffixes)."""
    moves = legal_moves(position) if legal is None else legal
    if move not in moves:
        raise ValueError(f"{move.uci()} is not legal in this position")
    return _san_body(position, move, moves) + _check_suffix(position, move)


def _check_suffix(position: Position, move: Move) -> str:
    after = push(position, move)
    if in_check(after):
        return "+" if has_legal_move(after) else "#"
    return ""


def _san_body(position: Position, move: Move, moves: list[Move]) -> str:
    origin, target, promotion = move
    kind = kind_of(position.board[origin])
    if kind == KING and abs(target - origin) == 2:
        return "O-O" if target > origin else "O-O-O"
    capture = is_capture(position, move)
    if kind == PAWN:
        text = ""
        if capture:
            text = square_name(origin)[0] + "x"
        text += square_name(target)
        if promotion:
            text += "=" + PIECE_LETTERS[promotion]
        return text
    text = PIECE_LETTERS[kind]
    others = [
        m
        for m in moves
        if m.to_square == target
        and m.from_square != origin
        and kind_of(position.board[m.from_square]) == kind
    ]
    if others:
        # PGN standard: the file if it separates every rival, else the rank if
        # it does, else both.
        same_file = any(o.from_square & 7 == origin & 7 for o in others)
        same_rank = any(o.from_square >> 3 == origin >> 3 for o in others)
        if not same_file:
            text += square_name(origin)[0]
        elif not same_rank:
            text += square_name(origin)[1]
        else:
            text += square_name(origin)
    if capture:
        text += "x"
    return text + square_name(target)


def parse_san(position: Position, text: str) -> Move:
    """Parse SAN by matching against the SAN of every legal move."""
    cleaned = text.strip().rstrip("!?").rstrip("+#").replace("0-0-0", "O-O-O").replace("0-0", "O-O")
    moves = legal_moves(position)
    matches = [m for m in moves if _san_body(position, m, moves) == cleaned]
    if not matches:
        # Accept over-disambiguated or LAN-like inputs by stripping the check suffix only.
        raise ValueError(f"no legal move matches SAN {text!r}")
    if len(matches) > 1:
        raise ValueError(f"ambiguous SAN {text!r}")
    return matches[0]


def parse_uci(position: Position, text: str) -> Move:
    """Parse a UCI move and require it to be legal."""
    move = Move.from_uci(text)
    if move not in legal_moves(position):
        raise ValueError(f"illegal UCI move {text!r}")
    return move
