"""M8: level-2 abstract observations, the level-3 plan model and the hierarchical agent.

Level-2 observation functions (deterministic, from the agent's side):

* ``phase_bin``: 2 (endgame) when the non-pawn material phase is below
  ``endgame_below``; otherwise 0 (opening) through move ``opening_fullmoves``
  and 1 (middlegame) after it. The phase is ``min((N + B + 2R + 4Q) / 24, 1)``
  over both sides' pieces.
* ``material_bin``: 0 (behind), 1 (level), 2 (ahead) by the agent-side material
  difference against ``±margin`` pawns.
* ``danger_bin``: own-king danger = enemy-attacked squares among the king and its
  neighbours, plus missing shield pawns (0 to 3, counted outside endgames);
  binned by ``edges`` into low, medium, high.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from gnn_chess.aif.agent import GNNChessAgent
from gnn_chess.aif.efe import entropy, kl, softmax
from gnn_chess.oracle.board import (
    BISHOP,
    KING,
    KING_TARGETS,
    KNIGHT,
    PAWN,
    PIECE_VALUES,
    QUEEN,
    ROOK,
    WHITE,
    Move,
    Position,
    color_of,
    in_check,
    is_attacked,
    is_capture,
    kind_of,
    piece_code,
)
from gnn_chess.oracle.game import Game

FloatArray = NDArray[np.float64]
_PHASE_WEIGHTS = {KNIGHT: 1, BISHOP: 1, ROOK: 2, QUEEN: 4}


def game_phase(position: Position) -> float:
    total = sum(_PHASE_WEIGHTS.get(kind_of(code), 0) for code in position.board if code)
    return min(total / 24.0, 1.0)


def phase_bin(position: Position, endgame_below: float, opening_fullmoves: int) -> int:
    if game_phase(position) < endgame_below:
        return 2
    return 0 if position.fullmove_number <= opening_fullmoves else 1


def material_balance(position: Position, agent: int) -> float:
    total = 0.0
    for code in position.board:
        if code:
            value = PIECE_VALUES[kind_of(code)]
            total += value if color_of(code) == agent else -value
    return total


def material_bin(position: Position, agent: int, margin: float) -> int:
    diff = material_balance(position, agent)
    if diff <= -margin:
        return 0
    return 2 if diff >= margin else 1


def king_danger(position: Position, agent: int, endgame_below: float) -> int:
    board = position.board
    try:
        king = board.index(piece_code(agent, KING))
    except ValueError:
        return 0
    zone = (king, *KING_TARGETS[king])
    attacked = sum(1 for sq in zone if is_attacked(board, sq, 1 - agent))
    missing = 0
    if game_phase(position) >= endgame_below:
        forward = 8 if agent == WHITE else -8
        pawn = piece_code(agent, PAWN)
        for df in (-1, 0, 1):
            file = (king & 7) + df
            target = king + forward + df
            if 0 <= file < 8 and 0 <= target < 64 and board[target] != pawn:
                missing += 1
    return attacked + missing


def danger_bin(position: Position, agent: int, edges: tuple[int, int], endgame_below: float) -> int:
    value = king_danger(position, agent, endgame_below)
    if value < edges[0]:
        return 0
    return 1 if value < edges[1] else 2


@dataclass(frozen=True)
class HierarchicalModel:
    """Level-3 plan model bound from ``hierarchical_m8.gnn.md``."""

    situations: tuple[str, ...]
    plans: tuple[str, ...]
    A: tuple[FloatArray, FloatArray, FloatArray]  # phase, material, danger
    C: tuple[FloatArray, FloatArray, FloatArray]
    B_situation: FloatArray  # [next, previous, plan in effect]
    B_plan: FloatArray  # [next, previous, selected plan]
    D_situation: FloatArray
    D_plan: FloatArray
    E: FloatArray
    W_plan: FloatArray
    gamma: float
    update_plies: int
    update_events: tuple[str, ...]
    endgame_below: float
    opening_fullmoves: int
    material_margin: float
    danger_edges: tuple[int, int]

    def observe_board(self, position: Position, agent: int) -> tuple[int, int, int]:
        return (
            phase_bin(position, self.endgame_below, self.opening_fullmoves),
            material_bin(position, agent, self.material_margin),
            danger_bin(position, agent, self.danger_edges, self.endgame_below),
        )

    def predict(self, q_situation: FloatArray, q_plan: FloatArray) -> FloatArray:
        """One window of situation dynamics under the plan belief."""
        out = np.zeros_like(q_situation)
        for p, weight in enumerate(q_plan):
            out += weight * (self.B_situation[:, :, p] @ q_situation)
        return out

    def update(self, prior: FloatArray, observation: tuple[int, int, int]) -> FloatArray:
        posterior = prior.copy()
        for matrix, o in zip(self.A, observation, strict=True):
            posterior = posterior * matrix[o]
        return posterior / posterior.sum()

    def plan_efe(self, q_situation: FloatArray, q_plan: FloatArray) -> FloatArray:
        """``G(u)`` for every plan selection over one window (risk + ambiguity)."""
        g = np.zeros(len(self.plans))
        for u in range(len(self.plans)):
            q_plan_next = self.B_plan[:, :, u] @ q_plan
            q_next = self.predict(q_situation, q_plan_next)
            for matrix, prefs in zip(self.A, self.C, strict=True):
                g[u] += kl(matrix @ q_next, softmax(prefs))
                g[u] += float(sum(q_next[s] * entropy(matrix[:, s]) for s in range(len(q_next))))
        return g

    def select(self, q_situation: FloatArray, q_plan: FloatArray) -> tuple[int, FloatArray]:
        g = self.plan_efe(q_situation, q_plan)
        q = softmax(np.log(np.maximum(self.E, 1e-300)) - self.gamma * g)
        return int(np.argmax(q)), g

    def level1_weights(self, q_plan: FloatArray) -> FloatArray:
        weights: FloatArray = q_plan @ self.W_plan
        return weights


@dataclass(frozen=True)
class PlanRecord:
    ply: int
    observation: tuple[int, int, int]
    situation: FloatArray
    plan_belief: FloatArray
    selected: int
    G: FloatArray


@dataclass
class HierarchicalAgent:
    """Level 3 (plans) over level 1 (the full-board planner), per SPEC §11."""

    inner: GNNChessAgent
    model: HierarchicalModel
    name: str = "gnn-hier"
    q_situation: FloatArray = field(init=False)
    q_plan: FloatArray = field(init=False)
    plan_log: list[PlanRecord] = field(default_factory=list, init=False)
    _decisions: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.reset()

    @property
    def type_names(self) -> tuple[str, ...]:
        return self.inner.type_names

    def reset(self) -> None:
        self.inner.reset()
        self.q_situation = self.model.D_situation.copy()
        self.q_plan = self.model.D_plan.copy()
        self.plan_log = []
        self._decisions = 0
        self._apply_plan()

    def _apply_plan(self) -> None:
        weights = self.model.level1_weights(self.q_plan)
        self.inner.rebind(replace(self.inner.params, W_eval=weights))

    def _event(self, game: Game) -> bool:
        if not game.moves:
            return False
        last: Move = game.moves[-1]
        before = game.positions[-2]
        capture = "capture" in self.model.update_events and is_capture(before, last)
        check = "check" in self.model.update_events and in_check(game.position)
        return capture or check

    def update_plan(self, game: Game) -> PlanRecord:
        agent = game.turn
        observation = self.model.observe_board(game.position, agent)
        prior = self.model.predict(self.q_situation, self.q_plan)
        self.q_situation = self.model.update(prior, observation)
        selected, g = self.model.select(self.q_situation, self.q_plan)
        self.q_plan = self.model.B_plan[:, :, selected] @ self.q_plan
        self._apply_plan()
        record = PlanRecord(
            ply=game.ply(),
            observation=observation,
            situation=self.q_situation.copy(),
            plan_belief=self.q_plan.copy(),
            selected=selected,
            G=g,
        )
        self.plan_log.append(record)
        return record

    def select_move(self, game: Game) -> Move:
        if self._decisions % self.model.update_plies == 0 or self._event(game):
            self.update_plan(game)
        self._decisions += 1
        return self.inner.select_move(game)

    def observe(self, before: Position, move: Move, ply: int = -1) -> object:
        return self.inner.observe(before, move, ply)
