"""Shared fixtures: random legal playouts used by several test modules."""

from __future__ import annotations

import random

import pytest

from gnn_chess.oracle.board import Position, legal_moves, push, starting_position


def random_positions(count: int, seed: int, max_plies: int = 120) -> list[Position]:
    """Positions sampled from seeded random legal playouts."""
    rng = random.Random(seed)
    positions: list[Position] = []
    while len(positions) < count:
        position = starting_position()
        for _ in range(rng.randrange(1, max_plies)):
            moves = legal_moves(position)
            if not moves:
                break
            position = push(position, rng.choice(moves))
        positions.append(position)
    return positions


@pytest.fixture(scope="session")
def sample_positions() -> list[Position]:
    return random_positions(60, seed=11)
