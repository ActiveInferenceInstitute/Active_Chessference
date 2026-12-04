"""Minichess baselines and the match runner (M1)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Protocol

from gnn_chess.oracle.board import PIECE_VALUES, WHITE, color_of, kind_of
from gnn_chess.variants import minichess as mc


class MiniAgent(Protocol):
    name: str

    def reset(self) -> None: ...
    def select_move(self, game: mc.MiniGame) -> mc.MiniMove: ...
    def observe(self, before: mc.MiniPosition, move: mc.MiniMove, ply: int = -1) -> object: ...


@dataclass
class RandomMiniAgent:
    seed: int = 0
    name: str = "random"
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._rng = random.Random(self.seed)

    def select_move(self, game: mc.MiniGame) -> mc.MiniMove:
        return self._rng.choice(game.legal_moves())

    def observe(self, before: mc.MiniPosition, move: mc.MiniMove, ply: int = -1) -> None:
        return None


def material(position: mc.MiniPosition, color: int) -> float:
    return sum(
        (1.0 if color_of(c) == color else -1.0) * PIECE_VALUES[kind_of(c)]
        for c in position.board
        if c
    )


@dataclass
class GreedyMiniAgent:
    seed: int = 0
    name: str = "greedy-material"
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._rng = random.Random(self.seed)

    def select_move(self, game: mc.MiniGame) -> mc.MiniMove:
        moves = game.legal_moves()
        self._rng.shuffle(moves)
        return max(moves, key=lambda m: material(mc.push(game.position, m), game.turn))

    def observe(self, before: mc.MiniPosition, move: mc.MiniMove, ply: int = -1) -> None:
        return None


@dataclass(frozen=True)
class MiniRecord:
    variant: str
    moves: tuple[str, ...]
    outcome: mc.MiniOutcome | None
    white: str
    black: str

    @property
    def plies(self) -> int:
        return len(self.moves)

    @property
    def result(self) -> str:
        return self.outcome.result() if self.outcome is not None else "*"


def play_mini_game(
    white: MiniAgent, black: MiniAgent, *, variant: mc.Variant = mc.GARDNER, max_plies: int = 150
) -> MiniRecord:
    game = mc.MiniGame(positions=[mc.start(variant)])
    agents = {WHITE: white, 1 - WHITE: black}
    for agent in agents.values():
        agent.reset()
    outcome = game.outcome()
    while outcome is None and game.ply() < max_plies:
        mover, other = agents[game.turn], agents[1 - game.turn]
        before = game.position
        move = mover.select_move(game)
        game.push(move)
        other.observe(before, move, game.ply() - 1)
        outcome = game.outcome()
    return MiniRecord(
        variant.name, tuple(mc.uci(variant, m) for m in game.moves), outcome, white.name, black.name
    )
