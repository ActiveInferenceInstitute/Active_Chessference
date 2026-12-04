"""Exact Bayesian belief over the hidden Black king's square (64 states).

Correction uses the referee's deterministic likelihoods; prediction uses the
declared defender model: when the rook can be captured the king takes it with
probability ``p_capture`` (1 if it is the only legal move), otherwise it moves
uniformly among its legal moves. Because every legal move keeps positive mass
whenever ``p_capture < 1``, the true square never loses support whatever the
real defender does.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from gnn_chess.kriegspiel.rules import (
    CAPTURED,
    Attempt,
    Response,
    black_moves,
    respond,
    white_to_move_valid,
)

FloatArray = NDArray[np.float64]
N = 64


def initial_belief(wk: int, wr: int) -> FloatArray:
    """Uniform prior over squares where the Black king can stand (White to move)."""
    mask = np.array([white_to_move_valid(wk, wr, s) for s in range(N)], dtype=np.float64)
    return mask / mask.sum()


def response_map(attempt: Attempt, wk: int, wr: int, belief: FloatArray) -> dict[int, Response]:
    """Referee response for every square with positive belief."""
    return {int(s): respond(attempt, wk, wr, int(s)) for s in np.flatnonzero(belief > 0)}


def response_distribution(responses: dict[int, Response], belief: FloatArray) -> FloatArray:
    q = np.zeros(len(Response))
    for s, r in responses.items():
        q[r] += belief[s]
    return q


def correct(belief: FloatArray, responses: dict[int, Response], observed: Response) -> FloatArray:
    """Condition the belief on an observed referee response."""
    posterior = np.zeros(N)
    for s, r in responses.items():
        if r == observed:
            posterior[s] = belief[s]
    total = posterior.sum()
    if total <= 0:
        raise ValueError(f"response {observed.name} has zero probability under the belief")
    out: FloatArray = posterior / total
    return out


def defender_transition(wk: int, wr: int, s: int, p_capture: float) -> list[tuple[int, float]]:
    """Declared defender model: distribution of the king's next square from ``s``."""
    moves = black_moves(wk, wr, s)
    if not moves:
        return []
    if wr != CAPTURED and wr in moves:
        others = [t for t in moves if t != wr]
        if not others:
            return [(wr, 1.0)]
        rest = (1.0 - p_capture) / len(others)
        return [(wr, p_capture), *((t, rest) for t in others)]
    return [(t, 1.0 / len(moves)) for t in moves]


def predict(belief: FloatArray, wk: int, wr: int, p_capture: float) -> tuple[FloatArray, float]:
    """Push the belief through Black's move.

    Returns the belief conditioned on the referee staying silent (no capture)
    and the predicted probability that the rook is captured.
    """
    silent = np.zeros(N)
    capture = 0.0
    for s in np.flatnonzero(belief > 0):
        for t, p in defender_transition(wk, wr, int(s), p_capture):
            if t == wr:
                capture += belief[s] * p
            else:
                silent[t] += belief[s] * p
    total = silent.sum()
    out: FloatArray = silent / total if total > 0 else silent
    return out, float(capture)
