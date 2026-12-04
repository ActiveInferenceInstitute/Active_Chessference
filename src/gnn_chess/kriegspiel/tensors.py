"""M9's position-dependent tensors at one placement of White's pieces.

The Kriegspiel document declares seven tensors without inline values because
they are recomputed from the observed White king and rook squares (``s_f1``,
``s_f2``) at every step: ``A_m0``, ``A_m1``, ``A_m4``, ``A_m5``, ``B_f0``,
``B_white`` and ``D_f0``. :func:`tensors_at` evaluates them at one placement
with the referee, belief and agent functions the agent itself runs, so they
can be drawn and inspected. Nothing here feeds back into play.

A column is ``NaN`` where the Black king cannot stand: for the tensors read
with White to move (``A_m0``, ``A_m4``, ``A_m5``, ``D_f0``) that is outside the
support of ``D_f0``; for Black's move (``A_m1``, ``B_f0``) it is a square that
is occupied or next to the White king, or one where Black has no legal move.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from gnn_chess.kriegspiel.agent import box_area
from gnn_chess.kriegspiel.belief import defender_transition, initial_belief
from gnn_chess.kriegspiel.rules import (
    CAPTURED,
    Announcement,
    Attempt,
    Response,
    apply,
    attempts,
    black_moves,
    chebyshev,
    respond,
)

FloatArray = NDArray[np.float64]
SQUARES = 64
AREAS = 65  # box area 0..64 (o_m4)
DISTANCES = 8  # Chebyshev distance 0..7 (o_m5)

#: The tensors :func:`tensors_at` returns; ``B_white`` is split by piece.
TENSORS = ("A_m0", "A_m1", "A_m4", "A_m5", "B_f0", "B_white", "D_f0")


def black_to_move_squares(wk: int, wr: int) -> list[int]:
    """Squares where the Black king can stand with Black to move and has a legal move."""
    return [
        s
        for s in range(SQUARES)
        if s not in (wk, wr) and chebyshev(s, wk) > 1 and black_moves(wk, wr, s)
    ]


def tensors_at(wk: int, wr: int, p_capture: float) -> dict[str, FloatArray]:
    """The seven position-dependent M9 tensors with White's king on ``wk`` and rook on ``wr``.

    Keys and shapes (``n`` attempts on White's own view, sorted by UCI as ``u_c0``):

    * ``A_m0`` ``[6, 64, n]``: referee response to each attempt by Black king square;
    * ``A_m1`` ``[2, 64]``: announcement after Black's move under the defender model;
    * ``A_m4`` ``[65, 64]``: area of the rook-bounded box that holds the king;
    * ``A_m5`` ``[8, 64]``: Chebyshev distance between the kings;
    * ``B_f0`` ``[64, 64]``: the defender model ``B[next, previous]``;
    * ``B_white_king`` ``[64, n]`` and ``B_white_rook`` ``[65, n]``: White's pieces after
      each attempt (the TransitionOracle handle ``B_white`` at this placement);
    * ``D_f0`` ``[64]``: uniform over the squares where the Black king can stand.
    """
    if wr == CAPTURED:
        raise ValueError("the stated placement must keep the rook on the board")
    moves: list[Attempt] = attempts(wk, wr)
    prior = initial_belief(wk, wr)
    white_to_move = [int(s) for s in np.flatnonzero(prior > 0)]
    black_to_move = black_to_move_squares(wk, wr)
    n = len(moves)

    a_m0 = np.full((len(Response), SQUARES, n), np.nan)
    a_m4 = np.full((AREAS, SQUARES), np.nan)
    a_m5 = np.full((DISTANCES, SQUARES), np.nan)
    for s in white_to_move:
        a_m0[:, s, :] = 0.0
        for k, attempt in enumerate(moves):
            a_m0[respond(attempt, wk, wr, s), s, k] = 1.0
        a_m4[:, s] = 0.0
        a_m4[box_area(wk, wr, s), s] = 1.0
        a_m5[:, s] = 0.0
        a_m5[chebyshev(wk, s), s] = 1.0

    a_m1 = np.full((len(Announcement), SQUARES), np.nan)
    b_f0 = np.full((SQUARES, SQUARES), np.nan)
    for s in black_to_move:
        b_f0[:, s] = 0.0
        for t, p in defender_transition(wk, wr, s, p_capture):
            b_f0[t, s] += p
        captured = float(b_f0[wr, s])
        a_m1[:, s] = (1.0 - captured, captured)

    king = np.zeros((SQUARES, n))
    rook = np.zeros((SQUARES + 1, n))
    for k, attempt in enumerate(moves):
        next_king, next_rook = apply(attempt, wk, wr)
        king[next_king, k] = 1.0
        rook[next_rook, k] = 1.0

    return {
        "A_m0": a_m0,
        "A_m1": a_m1,
        "A_m4": a_m4,
        "A_m5": a_m5,
        "B_f0": b_f0,
        "B_white_king": king,
        "B_white_rook": rook,
        "D_f0": prior,
    }
