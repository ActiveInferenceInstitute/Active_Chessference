"""M7: metareasoning over evaluation uncertainty — when is a deeper search worth it?

Before each move the agent runs the shallow full-board search (horizon 2). The
gap between the best and second-best shallow ``G`` is binned and read through
the M7 likelihood ``A_m0`` into a posterior over ``s``: the shallow rank (1, 2,
3, 4+) of the move a reference search would prefer. Two controls are scored:

* ``none``: play the shallow choice; it is right when ``s = 1``.
* ``deep``: run the deep search (``horizon_deep``) and play its choice; it is
  right when the deep readout's rank equals ``s`` (likelihood ``A_m1``), costs
  compute (``C_m3``), and its readout carries information about ``s``.

``G(u) = E[-ln σ(C_m2)] + E[-ln σ(C_m3)] - [u = deep] I(s ; o_m1)``; the agent
takes the minimum. The policy can be forced to ``never`` or ``always`` for the
E4 comparison.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from gnn_chess.aif.agent import GNNChessAgent
from gnn_chess.aif.efe import log_softmax, mutual_information
from gnn_chess.aif.planner import MoveEvaluation, Planner
from gnn_chess.oracle.board import Move, Position, transposition_key
from gnn_chess.oracle.game import Game

FloatArray = NDArray[np.float64]
POLICIES = ("efe", "never", "always")


@dataclass(frozen=True)
class MetaModel:
    """The M7 document's numbers, bound for the per-move query decision."""

    A_gap: FloatArray  # [gap bin, s]
    A_deep: FloatArray  # [deep rank bin, s]
    D: FloatArray
    C_correct: FloatArray
    C_compute: FloatArray
    gap_thresholds: FloatArray
    horizon_deep: int
    deep_beam_width: int
    deep_reply_beam: int

    def gap_bin(self, gap: float) -> int:
        return int(np.searchsorted(self.gap_thresholds, gap, side="right"))

    def posterior(self, gap: float) -> FloatArray:
        unnormalised = self.D * self.A_gap[self.gap_bin(gap)]
        result: FloatArray = unnormalised / unnormalised.sum()
        return result

    def efe(self, q: FloatArray) -> dict[str, dict[str, float]]:
        """Decomposed ``G`` of ``none`` and ``deep`` under the belief ``q`` over ``s``."""
        correct_cost = -log_softmax(self.C_correct)
        compute_cost = -log_softmax(self.C_compute)
        p_none = float(q[0])
        p_deep = float(sum(q[s] * self.A_deep[s, s] for s in range(len(q))))
        info = mutual_information(q, self.A_deep.T)
        out = {}
        for name, p_right, compute, epistemic in (
            ("none", p_none, compute_cost[0], 0.0),
            ("deep", p_deep, compute_cost[1], info),
        ):
            cost = (1 - p_right) * correct_cost[0] + p_right * correct_cost[1] + compute
            out[name] = {
                "p_right": p_right,
                "expected_cost": float(cost),
                "epistemic": float(epistemic),
                "G": float(cost - epistemic),
            }
        return out

    def decide(self, gap: float) -> tuple[bool, FloatArray, dict[str, dict[str, float]]]:
        q = self.posterior(gap)
        terms = self.efe(q)
        return terms["deep"]["G"] < terms["none"]["G"], q, terms


@dataclass(frozen=True)
class MetaDecision:
    ply: int
    gap: float
    posterior: FloatArray
    G_none: float
    G_deep: float
    queried: bool
    shallow_move: Move
    deep_move: Move | None
    seconds: float


def history_of(game: Game) -> Counter[tuple[tuple[int, ...], int, int, int]]:
    return Counter(transposition_key(p) for p in game.positions)


def shallow_gap(evaluations: list[MoveEvaluation]) -> float:
    return evaluations[1].G - evaluations[0].G if len(evaluations) > 1 else float("inf")


@dataclass
class MetaReasoningAgent:
    """Shallow full-board agent that buys a deep search when EFE says so."""

    inner: GNNChessAgent
    meta: MetaModel
    policy: str = "efe"
    name: str = "gnn-meta"
    log: list[MetaDecision] = field(default_factory=list, init=False)
    _deep: Planner = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        self._deep = Planner(
            replace(
                self.inner.params,
                horizon_plies=self.meta.horizon_deep,
                beam_width=self.meta.deep_beam_width,
                reply_beam=self.meta.deep_reply_beam,
            )
        )

    @property
    def type_names(self) -> tuple[str, ...]:
        return self.inner.type_names

    def reset(self) -> None:
        self.inner.reset()
        self.log = []

    def deep_evaluate(self, game: Game) -> list[MoveEvaluation]:
        return self._deep.evaluate(game.position, self.inner.belief, history=history_of(game))

    def select_move(self, game: Game) -> Move:
        start = time.perf_counter()
        shallow = self.inner.evaluate(game)
        if not shallow:
            raise ValueError("no legal move: the game is over")
        gap = shallow_gap(shallow)
        if len(shallow) == 1:
            query, q, terms = False, self.meta.D, self.meta.efe(self.meta.D)
        else:
            query, q, terms = self.meta.decide(gap)
        if self.policy == "never":
            query = False
        elif self.policy == "always":
            query = len(shallow) > 1
        deep_move = None
        choice = shallow[0].move
        if query:
            deep_move = self.deep_evaluate(game)[0].move
            choice = deep_move
        self.log.append(
            MetaDecision(
                ply=game.ply(),
                gap=gap,
                posterior=q,
                G_none=terms["none"]["G"],
                G_deep=terms["deep"]["G"],
                queried=query,
                shallow_move=shallow[0].move,
                deep_move=deep_move,
                seconds=time.perf_counter() - start,
            )
        )
        return choice

    def observe(self, before: Position, move: Move, ply: int = -1) -> object:
        return self.inner.observe(before, move, ply)


def sample_positions(seeds: range, count: int, *, stride: int = 3, per_game: int = 2) -> list[Game]:
    """Agent-to-move game prefixes from seeded games against typed opponents.

    The shallow agent plays one colour (alternating with the seed) against a
    synthetic opponent whose type cycles with the seed; every ``stride``-th
    agent decision from the third onwards is kept (at most ``per_game`` per game)
    until ``count`` prefixes exist.
    """
    from gnn_chess.play.agents import TypedOpponent

    agent = GNNChessAgent.from_model()
    games: list[Game] = []
    for seed in seeds:
        opponent = TypedOpponent(agent.params.types, seed % agent.params.types.size, seed=seed)
        agent.reset()
        opponent.reset()
        game = Game()
        agent_color = seed % 2
        decisions = 0
        kept = 0
        while game.outcome(claim_draws=True) is None and game.ply() < 80 and kept < per_game:
            if game.turn == agent_color:
                if decisions >= 2 and decisions % stride == 0 and len(game.legal_moves()) > 1:
                    games.append(Game(positions=list(game.positions), moves=list(game.moves)))
                    kept += 1
                    if len(games) >= count:
                        return games
                move = agent.select_move(game)
                decisions += 1
            else:
                move = opponent.select_move(game)
                agent.observe(game.position, move)
            game.push(move)
    return games
