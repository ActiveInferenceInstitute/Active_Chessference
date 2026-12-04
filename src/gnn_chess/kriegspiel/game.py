"""Play blind KRK games between a White agent and a Black defender."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from gnn_chess.kriegspiel.belief import correct, initial_belief, predict, response_map
from gnn_chess.kriegspiel.rules import (
    CAPTURED,
    Attempt,
    Response,
    apply,
    black_moves,
    respond,
    white_to_move_valid,
)

FloatArray = NDArray[np.float64]
Defender = Callable[[int, int, int, random.Random], int]


class WhiteAgent(Protocol):
    name: str

    def choose(self, wk: int, wr: int, belief: FloatArray, tried: set[Attempt]) -> Attempt: ...


def uniform_defender(wk: int, wr: int, bk: int, rng: random.Random) -> int:
    return rng.choice(black_moves(wk, wr, bk))


def capturing_defender(wk: int, wr: int, bk: int, rng: random.Random) -> int:
    moves = black_moves(wk, wr, bk)
    return wr if wr in moves else rng.choice(moves)


DEFENDERS: dict[str, Defender] = {"uniform": uniform_defender, "capturing": capturing_defender}


@dataclass
class GameRecord:
    result: str  # checkmate | stalemate | rook_captured | unfinished
    white_moves: int
    illegal_attempts: int
    max_attempts_in_a_turn: int
    true_mass: list[float] = field(default_factory=list)  # belief on the true square each turn
    beliefs: list[FloatArray] = field(default_factory=list)
    positions: list[tuple[int, int, int]] = field(default_factory=list)


def random_start(rng: random.Random) -> tuple[int, int, int]:
    while True:
        wk, wr, bk = rng.sample(range(64), 3)
        if white_to_move_valid(wk, wr, bk):
            return wk, wr, bk


def play(
    agent: WhiteAgent,
    start: tuple[int, int, int],
    defender: Defender,
    *,
    p_capture: float,
    seed: int = 0,
    max_white_moves: int = 60,
    max_attempts: int = 64,
    keep_beliefs: bool = False,
) -> GameRecord:
    """Play one game; the referee and the belief filter both use the oracle-checked rules."""
    rng = random.Random(seed)
    wk, wr, bk = start
    belief = initial_belief(wk, wr)
    record = GameRecord("unfinished", 0, 0, 0)
    while record.white_moves < max_white_moves:
        record.true_mass.append(float(belief[bk]))
        record.positions.append((wk, wr, bk))
        if keep_beliefs:
            record.beliefs.append(belief.copy())
        tried: set[Attempt] = set()
        while True:
            attempt = agent.choose(wk, wr, belief, tried)
            tried.add(attempt)
            responses = response_map(attempt, wk, wr, belief)
            observed = respond(attempt, wk, wr, bk)
            belief = correct(belief, responses, observed)
            if observed != Response.ILLEGAL:
                break
            record.illegal_attempts += 1
            if len(tried) > max_attempts:
                raise RuntimeError("attempt cap exceeded")
        record.max_attempts_in_a_turn = max(record.max_attempts_in_a_turn, len(tried))
        wk, wr = apply(attempt, wk, wr)
        record.white_moves += 1
        if observed == Response.CHECKMATE:
            record.result = "checkmate"
            return record
        if observed == Response.STALEMATE:
            record.result = "stalemate"
            return record
        bk_next = defender(wk, wr, bk, rng)
        if bk_next == wr:
            record.result = "rook_captured"
            wr = CAPTURED
            return record
        bk = bk_next
        belief, _ = predict(belief, wk, wr, p_capture)
    return record
