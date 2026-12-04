"""Compute measurement: positions evaluated, legal-move generations, wall time.

Counting reads two process-level counters (``features`` calls and planner
legal-move generations); it never changes a value, so agents choose the same
moves with and without measurement (``tests/test_rating.py`` checks this).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from gnn_chess.aif.planner import generation_count
from gnn_chess.encode.features import evaluation_count


@dataclass
class Measurement:
    evaluations: int = 0
    generations: int = 0
    seconds: float = 0.0


@dataclass
class Tally:
    """Accumulated compute of one side over a game."""

    moves: int = 0
    evaluations: int = 0
    generations: int = 0
    seconds: float = 0.0
    per_move_evaluations: list[int] = field(default_factory=list)

    def add(self, m: Measurement) -> None:
        self.moves += 1
        self.evaluations += m.evaluations
        self.generations += m.generations
        self.seconds += m.seconds
        self.per_move_evaluations.append(m.evaluations)


@contextmanager
def measure() -> Iterator[Measurement]:
    """Measure the compute spent inside the ``with`` block."""
    result = Measurement()
    e0, g0, t0 = evaluation_count(), generation_count(), time.perf_counter()
    try:
        yield result
    finally:
        result.evaluations = evaluation_count() - e0
        result.generations = generation_count() - g0
        result.seconds = time.perf_counter() - t0
