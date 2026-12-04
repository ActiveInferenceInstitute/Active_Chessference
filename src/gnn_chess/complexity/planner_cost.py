"""Deterministic planner cost: positions evaluated per decision, measured and modelled.

The full-board planner calls :func:`gnn_chess.encode.features.features` once per
position it evaluates. :func:`count_evaluations` reads the encoder's process-wide
call counter (the same one the rating experiments use) before and after the
block; counting never changes a value.
"""

from __future__ import annotations

import contextlib
import random
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from gnn_chess.encode.features import evaluation_count
from gnn_chess.oracle.board import Position, legal_moves, push, starting_position


@dataclass
class Counter:
    calls: int = 0


@contextlib.contextmanager
def count_evaluations() -> Iterator[Counter]:
    """Count feature evaluations made inside the block (set when the block exits)."""
    counter = Counter()
    start = evaluation_count()
    try:
        yield counter
    finally:
        counter.calls = evaluation_count() - start


def position_set(count: int, seed: int = 3, min_ply: int = 6, max_ply: int = 24) -> list[Position]:
    """Seeded middlegame-ish positions from random legal play (plus the start)."""
    rng = random.Random(seed)
    positions = [starting_position()]
    while len(positions) < count:
        position = starting_position()
        for _ in range(rng.randrange(min_ply, max_ply)):
            moves = legal_moves(position)
            if not moves:
                break
            position = push(position, rng.choice(moves))
        if legal_moves(position):
            positions.append(position)
    return positions


def analytic_evaluations(b: float, horizon: int, beam: int, reply_beam: int) -> float:
    """Feature evaluations per decision for uniform branching ``b`` (no early terminals).

    h1: b · 1 (a leaf after each own move); h2: b · b (every reply evaluated);
    h3: b · (b + R·(b + B)) (replies, then the agent's ranked moves and their leaves);
    h4: b · (b + R·(b + B·b)).
    """
    r, k = min(reply_beam, b), min(beam, b)
    if horizon == 1:
        return b
    if horizon == 2:
        return b * b
    if horizon == 3:
        return b * (b + r * (b + k))
    if horizon == 4:
        return b * (b + r * (b + k * b))
    raise ValueError("the analytic model covers horizons 1-4")


def measure(
    positions: list[Position], settings: list[tuple[int, int, int]]
) -> list[dict[str, Any]]:
    """Evaluations per decision for each ``(horizon, beam, reply_beam)`` on ``positions``."""
    from gnn_chess.aif.planner import Planner
    from gnn_chess.gnn.binding import bind_full_board
    from gnn_chess.models import load

    spec = load("full_board_m5")
    rows: list[dict[str, Any]] = []
    branching = [len(legal_moves(p)) for p in positions]
    b_mean = float(np.mean(branching))
    for horizon, beam, reply_beam in settings:
        params = bind_full_board(
            spec, horizon_plies=horizon, beam_width=beam, reply_beam=reply_beam
        )
        planner = Planner(params)
        counts = []
        for position in positions:
            with count_evaluations() as counter:
                planner.evaluate(position, params.D_type)
            counts.append(counter.calls)
        predicted = [analytic_evaluations(float(b), horizon, beam, reply_beam) for b in branching]
        rows.append(
            {
                "horizon": horizon,
                "beam": beam,
                "reply_beam": reply_beam,
                "positions": len(positions),
                "mean_root_branching": round(b_mean, 3),
                "mean_evaluations": round(float(np.mean(counts)), 1),
                "min_evaluations": int(min(counts)),
                "max_evaluations": int(max(counts)),
                "analytic_mean": round(float(np.mean(predicted)), 1),
                "analytic_at_mean_b": round(
                    analytic_evaluations(b_mean, horizon, beam, reply_beam), 1
                ),
                "per_position": counts,
            }
        )
    return rows
