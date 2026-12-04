"""Hexapawn: a 3x3 pawn-only chess variant used as the M0 exact exemplar.

Rules (Gardner, 1962): each side has three pawns on its back rank. A pawn moves
one square straight forward onto an empty square or captures one square
diagonally forward. A player wins by reaching the far rank, by capturing every
enemy pawn, or when the opponent has no legal move on their turn.

Squares are ``a1 = 0`` … ``c3 = 8`` (file = ``sq % 3``, rank = ``sq // 3``).
White pawns start on rank 1 and move up; black pawns start on rank 3.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache

WHITE = 0
BLACK = 1
EMPTY = 0
WHITE_PAWN = 1
BLACK_PAWN = 2
FILES = "abc"


def square_name(square: int) -> str:
    return FILES[square % 3] + str(square // 3 + 1)


@dataclass(frozen=True, slots=True, order=True)
class HexState:
    """A Hexapawn position and the side to move."""

    board: tuple[int, ...]
    turn: int

    def key(self) -> str:
        cells = "".join(".PB"[c] for c in self.board)
        return f"{cells}/{'wb'[self.turn]}"


@dataclass(frozen=True, slots=True, order=True)
class HexMove:
    from_square: int
    to_square: int

    def uci(self) -> str:
        return square_name(self.from_square) + square_name(self.to_square)


START = HexState((1, 1, 1, 0, 0, 0, 2, 2, 2), WHITE)


def legal_moves(state: HexState) -> list[HexMove]:
    """Legal moves in canonical sorted-UCI order."""
    me = WHITE_PAWN if state.turn == WHITE else BLACK_PAWN
    enemy = BLACK_PAWN if me == WHITE_PAWN else WHITE_PAWN
    step = 3 if state.turn == WHITE else -3
    moves: list[HexMove] = []
    for square, code in enumerate(state.board):
        if code != me:
            continue
        target = square + step
        if not 0 <= target < 9:
            continue
        if state.board[target] == EMPTY:
            moves.append(HexMove(square, target))
        file = square % 3
        for df in (-1, 1):
            if 0 <= file + df < 3 and state.board[target + df] == enemy:
                moves.append(HexMove(square, target + df))
    moves.sort(key=HexMove.uci)
    return moves


def push(state: HexState, move: HexMove) -> HexState:
    if move not in legal_moves(state):
        raise ValueError(f"illegal Hexapawn move {move.uci()} in {state.key()}")
    board = list(state.board)
    board[move.to_square] = board[move.from_square]
    board[move.from_square] = EMPTY
    return HexState(tuple(board), 1 - state.turn)


def winner(state: HexState) -> int | None:
    """Winner of a position reached after a move, or ``None`` if play continues."""
    board = state.board
    if any(board[s] == WHITE_PAWN for s in (6, 7, 8)) or BLACK_PAWN not in board:
        return WHITE
    if any(board[s] == BLACK_PAWN for s in (0, 1, 2)) or WHITE_PAWN not in board:
        return BLACK
    if not legal_moves(state):
        return 1 - state.turn
    return None


def reachable_states() -> list[HexState]:
    """Every position reachable from the start, sorted canonically."""
    seen: set[HexState] = set()
    stack = [START]
    while stack:
        state = stack.pop()
        if state in seen:
            continue
        seen.add(state)
        if winner(state) is None:
            stack.extend(push(state, move) for move in legal_moves(state))
    return sorted(seen)


@cache
def solve(state: HexState) -> int:
    """Game-theoretic winner with perfect play from ``state`` (negamax)."""
    result = winner(state)
    if result is not None:
        return result
    outcomes = [solve(push(state, move)) for move in legal_moves(state)]
    return state.turn if state.turn in outcomes else 1 - state.turn


def winning_moves(state: HexState) -> list[HexMove]:
    """Moves that preserve a forced win for the side to move (empty if lost)."""
    return [m for m in legal_moves(state) if solve(push(state, m)) == state.turn]


def iter_games(state: HexState = START) -> Iterator[tuple[HexMove, ...]]:
    """Enumerate every complete game from ``state`` (small: used by tests)."""
    if winner(state) is not None:
        yield ()
        return
    for move in legal_moves(state):
        for tail in iter_games(push(state, move)):
            yield (move, *tail)
