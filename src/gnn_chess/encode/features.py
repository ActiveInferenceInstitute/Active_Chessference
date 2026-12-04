"""Deterministic position features (spec §11.3), in pawn units, from White's side.

These feature functions are part of the oracle layer: the full-board GNN model
declares feature weights (``W_eval`` for the agent, ``W_opp`` per opponent type)
and this module supplies the feature vector they multiply. Every feature is
antisymmetric under the colour flip (``features(flip(p)) == -features(p)``),
which the property tests check.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from gnn_chess.oracle.board import (
    BISHOP,
    BLACK,
    KING,
    KING_TARGETS,
    KNIGHT,
    PAWN,
    PIECE_VALUES,
    QUEEN,
    ROOK,
    WHITE,
    Position,
    attackers,
    color_of,
    kind_of,
    pseudo_legal_moves,
)

FEATURE_NAMES: tuple[str, ...] = (
    "material",
    "piece_square",
    "mobility",
    "king_safety",
    "pawn_structure",
    "threats",
    "mop_up",
)
NUM_FEATURES = len(FEATURE_NAMES)


def _center_distance(square: int) -> float:
    file, rank = square & 7, square >> 3
    return max(abs(file - 3.5), abs(rank - 3.5)) - 0.5  # 0 (centre) .. 3 (rim)


def _build_pst() -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]:
    """Piece-square bonuses for White (index by kind, square); Black mirrors ranks."""
    middlegame: list[tuple[float, ...]] = [tuple(0.0 for _ in range(64))]
    endgame: list[tuple[float, ...]] = [tuple(0.0 for _ in range(64))]
    pawn_advance = (0.0, 0.0, 0.05, 0.1, 0.2, 0.35, 0.6, 0.0)
    for kind in range(1, 7):
        mg: list[float] = []
        eg: list[float] = []
        for square in range(64):
            file, rank = square & 7, square >> 3
            d = _center_distance(square)
            if kind == PAWN:
                central = 0.1 if file in (3, 4) and rank in (3, 4) else 0.0
                value = pawn_advance[rank] + central
                mg.append(value)
                eg.append(pawn_advance[rank] * 1.5)
            elif kind == KNIGHT:
                mg.append((1.5 - d) * 0.15)
                eg.append((1.5 - d) * 0.1)
            elif kind == BISHOP:
                mg.append((1.5 - d) * 0.08)
                eg.append((1.5 - d) * 0.06)
            elif kind == ROOK:
                mg.append(0.2 if rank == 6 else 0.0)
                eg.append(0.1 if rank == 6 else 0.0)
            elif kind == QUEEN:
                mg.append((1.5 - d) * 0.04)
                eg.append((1.5 - d) * 0.06)
            else:
                shelter = 0.3 if square in (1, 2, 6) else 0.0
                mg.append(shelter - 0.15 * rank)
                eg.append((1.5 - d) * 0.15)
        middlegame.append(tuple(mg))
        endgame.append(tuple(eg))
    return tuple(middlegame), tuple(endgame)


PST_MIDDLEGAME, PST_ENDGAME = _build_pst()


def _mirror(square: int) -> int:
    return square ^ 56


def _phase(board: tuple[int, ...]) -> float:
    """1.0 with full non-pawn material, falling to 0.0 in bare endgames."""
    weights = {KNIGHT: 1, BISHOP: 1, ROOK: 2, QUEEN: 4}
    total = sum(weights.get(kind_of(c), 0) for c in board if c)
    return min(total / 24.0, 1.0)


def _pseudo_mobility(position: Position, color: int) -> int:
    probe = position if position.turn == color else Position(position.board, color, 0, -1, 0, 1)
    return sum(
        1 for m in pseudo_legal_moves(probe) if kind_of(position.board[m.from_square]) != KING
    )


def _king_safety(board: tuple[int, ...], color: int, phase: float) -> float:
    try:
        king = board.index(KING + 6 * color)
    except ValueError:
        return 0.0
    enemy = 1 - color
    forward = 8 if color == WHITE else -8
    pawn = PAWN + 6 * color
    shield = 0
    for df in (-1, 0, 1):
        file = (king & 7) + df
        target = king + forward + df
        if 0 <= file < 8 and 0 <= target < 64 and board[target] == pawn:
            shield += 1
    pressure = sum(1 for sq in KING_TARGETS[king] if attackers(board, sq, enemy))
    return phase * (0.15 * shield - 0.1 * pressure)


def _pawn_structure(board: tuple[int, ...], color: int) -> float:
    pawn = PAWN + 6 * color
    enemy_pawn = PAWN + 6 * (1 - color)
    files = [0] * 8
    squares = [sq for sq in range(64) if board[sq] == pawn]
    for sq in squares:
        files[sq & 7] += 1
    score = 0.0
    for f, count in enumerate(files):
        if count > 1:
            score -= 0.2 * (count - 1)
        if count and (f == 0 or not files[f - 1]) and (f == 7 or not files[f + 1]):
            score -= 0.15 * count
    for sq in squares:
        file, rank = sq & 7, sq >> 3
        ahead = range(rank + 1, 8) if color == WHITE else range(rank - 1, -1, -1)
        blocked = any(
            board[r * 8 + f] == enemy_pawn
            for r in ahead
            for f in (file - 1, file, file + 1)
            if 0 <= f < 8
        )
        if not blocked:
            advance = rank if color == WHITE else 7 - rank
            score += 0.1 + 0.05 * advance
    return score


def _largest_hanging(board: tuple[int, ...], color: int) -> float:
    """Value of the most valuable piece of ``color`` that is en prise."""
    enemy = 1 - color
    worst = 0.0
    for sq, code in enumerate(board):
        if not code or color_of(code) != color:
            continue
        kind = kind_of(code)
        if kind == KING:
            continue
        hitters = attackers(board, sq, enemy)
        if not hitters:
            continue
        value = PIECE_VALUES[kind]
        cheapest = min(
            PIECE_VALUES[kind_of(board[a])] if kind_of(board[a]) != KING else 100.0 for a in hitters
        )
        defended = bool(attackers(board, sq, color))
        if not defended:
            worst = max(worst, value)
        elif cheapest < value:
            worst = max(worst, value - cheapest)
    return worst


def _mop_up(board: tuple[int, ...], material: float, phase: float) -> float:
    """Endgame conversion: drive the losing king to the rim and close in with ours.

    Active only with a clear material edge (>= 3 pawns) in a reduced position.
    """
    if abs(material) < 3.0 or phase > 0.5:
        return 0.0
    winner = WHITE if material > 0 else BLACK
    try:
        strong = board.index(KING + 6 * winner)
        weak = board.index(KING + 6 * (1 - winner))
    except ValueError:
        return 0.0
    distance = abs((strong & 7) - (weak & 7)) + abs((strong >> 3) - (weak >> 3))
    value = (1.0 - phase) * (0.15 * _center_distance(weak) + 0.05 * (14 - distance))
    return value if winner == WHITE else -value


# Positions evaluated in this process (read by gnn_chess.rating.compute; no effect on values).
_EVALUATIONS = [0]


def evaluation_count() -> int:
    """Number of :func:`features` calls made in this process so far."""
    return _EVALUATIONS[0]


def features(position: Position) -> NDArray[np.float64]:
    """Feature vector (White minus Black), see :data:`FEATURE_NAMES`."""
    _EVALUATIONS[0] += 1
    board = position.board
    phase = _phase(board)
    material = 0.0
    pst = 0.0
    for sq, code in enumerate(board):
        if not code:
            continue
        kind = kind_of(code)
        if color_of(code) == WHITE:
            material += PIECE_VALUES[kind]
            pst += phase * PST_MIDDLEGAME[kind][sq] + (1 - phase) * PST_ENDGAME[kind][sq]
        else:
            material -= PIECE_VALUES[kind]
            m = _mirror(sq)
            pst -= phase * PST_MIDDLEGAME[kind][m] + (1 - phase) * PST_ENDGAME[kind][m]
    mobility = 0.1 * (_pseudo_mobility(position, WHITE) - _pseudo_mobility(position, BLACK))
    king = _king_safety(board, WHITE, phase) - _king_safety(board, BLACK, phase)
    pawns = _pawn_structure(board, WHITE) - _pawn_structure(board, BLACK)
    hang_white = _largest_hanging(board, WHITE)
    hang_black = _largest_hanging(board, BLACK)
    if position.turn == WHITE:
        threats = 0.9 * hang_black - 0.3 * hang_white
    else:
        threats = 0.3 * hang_black - 0.9 * hang_white
    mop_up = _mop_up(board, material, phase)
    return np.array([material, pst, mobility, king, pawns, threats, mop_up], dtype=np.float64)


def flip(position: Position) -> Position:
    """Colour flip: mirror ranks, swap piece colours, swap castling and side to move."""
    board = [0] * 64
    for sq, code in enumerate(position.board):
        if code:
            board[_mirror(sq)] = code + 6 if code <= 6 else code - 6
    rights = ((position.castling & 3) << 2) | ((position.castling >> 2) & 3)
    ep = _mirror(position.ep_square) if position.ep_square >= 0 else -1
    return Position(
        tuple(board),
        1 - position.turn,
        rights,
        ep,
        position.halfmove_clock,
        position.fullmove_number,
    )
