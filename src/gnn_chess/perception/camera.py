"""Synthetic camera model: the declared 13x13 per-square confusion matrix ``A_sq``.

``A_sq[o, v]`` is the probability of reading value ``o`` on a square whose true
value is ``v`` (0 empty, 1..6 white P N B R Q K, 7..12 black). With noise
``eps`` a piece is read correctly with probability ``1 - eps``; the rest goes
0.4 eps to the same piece in the other colour, 0.4 eps to similar shapes in the
same colour, and 0.2 eps to an empty square. An empty square is read
correctly with probability ``1 - eps/2`` and as a pawn of either colour with
``eps/4`` each (clutter). ``eps = 0`` is the identity, the fully observed board
of M5. This is a declared assumption standing in for a calibrated classifier.
"""

from __future__ import annotations

import random

import numpy as np
from numpy.typing import NDArray

from gnn_chess.oracle.board import BISHOP, KING, KNIGHT, PAWN, QUEEN, ROOK

FloatArray = NDArray[np.float64]
SIMILAR: dict[int, tuple[int, ...]] = {
    PAWN: (BISHOP,),
    KNIGHT: (BISHOP,),
    BISHOP: (PAWN, KNIGHT),
    ROOK: (QUEEN,),
    QUEEN: (KING, ROOK),
    KING: (QUEEN,),
}
COLOUR_SHARE, SHAPE_SHARE, EMPTY_SHARE = 0.4, 0.4, 0.2


def confusion_matrix(noise: float) -> FloatArray:
    """Column-stochastic ``A_sq`` for a noise level in [0, 1)."""
    if not 0.0 <= noise < 1.0:
        raise ValueError("noise must be in [0, 1)")
    a = np.zeros((13, 13))
    a[0, 0] = 1.0 - noise / 2
    a[1, 0] += noise / 4
    a[7, 0] += noise / 4
    for colour in (0, 1):
        for kind in range(1, 7):
            v = kind + 6 * colour
            a[v, v] += 1.0 - noise
            a[kind + 6 * (1 - colour), v] += COLOUR_SHARE * noise
            for other in SIMILAR[kind]:
                a[other + 6 * colour, v] += SHAPE_SHARE * noise / len(SIMILAR[kind])
            a[0, v] += EMPTY_SHARE * noise
    return a


def observe(board: tuple[int, ...], a_sq: FloatArray, rng: random.Random) -> tuple[int, ...]:
    """Sample one noisy reading of every square."""
    values = range(13)
    return tuple(rng.choices(values, weights=a_sq[:, v].tolist())[0] for v in board)
