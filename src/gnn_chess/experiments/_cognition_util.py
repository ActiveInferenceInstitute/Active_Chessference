"""Shared helpers for the cognition experiments (timing wrapper, tallies)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from gnn_chess.oracle.board import Move, Position
from gnn_chess.oracle.game import Game, Outcome


@dataclass
class Timed:
    """Wrap an agent and accumulate the wall time of its own decisions."""

    agent: Any
    seconds: float = 0.0
    moves: int = 0
    name: str = field(init=False)

    def __post_init__(self) -> None:
        self.name = str(self.agent.name)

    def reset(self) -> None:
        self.agent.reset()

    def select_move(self, game: Game) -> Move:
        start = time.perf_counter()
        move: Move = self.agent.select_move(game)
        self.seconds += time.perf_counter() - start
        self.moves += 1
        return move

    def observe(self, before: Position, move: Move, ply: int = -1) -> object:
        return self.agent.observe(before, move, ply)

    @property
    def seconds_per_move(self) -> float:
        return round(self.seconds / self.moves, 3) if self.moves else 0.0


def score(outcome: Outcome | None, agent_white: bool) -> str:
    if outcome is None:
        return "unfinished"
    if outcome.winner is None:
        return "draw"
    return "win" if (outcome.winner == 0) == agent_white else "loss"


def empty_tally() -> dict[str, int]:
    return {"win": 0, "draw": 0, "loss": 0, "unfinished": 0}
