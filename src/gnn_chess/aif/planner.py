"""Bounded sophisticated-inference planning over the full-board model (M5/M6).

The planner evaluates the expected free energy of each legal move of the agent
using the rules oracle as the transition model (tier T-C), the opponent-type
mixture as the reply model, and two preference modalities at the planning
horizon (spec §9.1, §12.5):

* the eventual outcome (loss, draw, win), predicted by a logistic outcome model
  of the agent's evaluation (exact at terminal positions);
* the evaluation readout, a binned observation of the agent's evaluation with
  a linear log preference (layered preference of spec §9.1).

Per move it reports ``expected_cost`` (``E_q(o)[-ln softmax(C)]`` over both
modalities), ``epistemic`` (expected information gain about the opponent type
from the reply the move invites: the probing term of spec §10.4), the outcome
entropy and ambiguity, and, for horizons beyond two plies, ``future``: the
expected EFE of the agent's own continuation over a reply beam. Whether the
state information gain (outcome entropy minus ambiguity) enters ``G`` is a
declared model parameter (``state_information_gain``).

This is a bounded recursion in the style of sophisticated inference; no claim
of equivalence with the published scheme is made beyond what tests show.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from gnn_chess.aif.efe import (
    EFEComponents,
    bayes_update,
    entropy,
    log_softmax,
    mutual_information,
    softmax,
)
from gnn_chess.aif.opponent import OpponentTypes
from gnn_chess.encode.features import features
from gnn_chess.oracle.board import (
    WHITE,
    Move,
    Position,
    has_legal_move,
    in_check,
    is_insufficient_material,
    legal_moves,
    push,
    transposition_key,
)

FloatArray = NDArray[np.float64]
LOSS, DRAW, WIN = 0, 1, 2
OUTCOME_NAMES = ("loss", "draw", "win")
HistoryKeys = Counter[tuple[tuple[int, ...], int, int, int]]


@dataclass(frozen=True)
class FullBoardParams:
    """Numeric content of the full-board GNN document, bound for planning."""

    A_sq: FloatArray
    C_out: FloatArray
    eval_bins: FloatArray
    C_eval: FloatArray
    W_eval: FloatArray
    k_eval: float
    draw_band: float
    gamma: float
    types: OpponentTypes
    D_type: FloatArray
    horizon_plies: int = 2
    beam_width: int = 4
    reply_beam: int = 4
    candidate_limit: int = 0
    include_state_information: bool = False
    include_parameter_information: bool = True
    #: Weight of the opponent-type information gain in ``G`` (1 = declared model).
    epistemic_weight: float = 1.0
    #: Sophisticated planning updates the type belief after each hypothetical
    #: reply; ``False`` keeps the current belief throughout the plan.
    anticipate_beliefs: bool = True

    def __post_init__(self) -> None:
        if self.A_sq.shape != (13, 13) or not np.allclose(self.A_sq.sum(axis=0), 1.0):
            raise ValueError("A_sq must be a 13x13 column-stochastic matrix")
        if self.C_out.shape != (3,):
            raise ValueError("C_out covers (loss, draw, win)")
        if self.eval_bins.shape != self.C_eval.shape or self.eval_bins.ndim != 1:
            raise ValueError("eval bins and C_eval must be matching vectors")
        if np.any(np.diff(self.eval_bins) <= 0):
            raise ValueError("eval bins must be strictly increasing")
        if self.horizon_plies < 1:
            raise ValueError("horizon_plies must be at least 1")
        if self.epistemic_weight < 0:
            raise ValueError("epistemic_weight must be non-negative")
        if not np.isclose(self.D_type.sum(), 1.0):
            raise ValueError("D_type must be a distribution")


@dataclass(frozen=True)
class MoveEvaluation:
    move: Move
    efe: EFEComponents
    outcome: FloatArray
    evaluation: float = 0.0
    reply_entropy: float = 0.0
    probability: float = 0.0

    @property
    def G(self) -> float:
        return self.efe.total


@dataclass(frozen=True)
class _Leaf:
    cost: float
    outcome: FloatArray
    evaluation: float
    ambiguity: float


@dataclass
class Planner:
    params: FullBoardParams
    _square_entropy: FloatArray = field(init=False, repr=False)
    _out_cost: FloatArray = field(init=False, repr=False)
    _eval_cost: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        a = self.params.A_sq
        self._square_entropy = np.array([entropy(a[:, v]) for v in range(13)])
        self._out_cost = -log_softmax(self.params.C_out)
        self._eval_cost = -log_softmax(self.params.C_eval)

    # ------------------------------------------------------------ preferences

    def evaluation(self, position: Position, agent: int, feats: FloatArray | None = None) -> float:
        f = features(position) if feats is None else feats
        return float(self.params.W_eval @ f) * (1.0 if agent == WHITE else -1.0)

    def outcome_model(self, e: float) -> FloatArray:
        """Bootstrap ``P(loss, draw, win)`` from the agent-side evaluation (logistic)."""
        k, band = self.params.k_eval, self.params.draw_band
        p_win = 1.0 / (1.0 + np.exp(-k * (e - band)))
        p_loss = 1.0 / (1.0 + np.exp(-k * (-e - band)))
        return np.array([p_loss, max(0.0, 1.0 - p_win - p_loss), p_win])

    def eval_cost(self, e: float) -> float:
        """``-ln P(o_eval)`` of the readout, linearly interpolated between bin centres."""
        bins = self.params.eval_bins
        return float(np.interp(np.clip(e, bins[0], bins[-1]), bins, self._eval_cost))

    def ambiguity(self, position: Position) -> float:
        return float(sum(self._square_entropy[code] for code in position.board))

    def _leaf(
        self,
        position: Position,
        agent: int,
        terminal: FloatArray | None,
        feats: FloatArray | None = None,
    ) -> _Leaf:
        if terminal is not None:
            bins = self.params.eval_bins
            e = float(bins[-1] if terminal[WIN] == 1 else bins[0] if terminal[LOSS] == 1 else 0.0)
            outcome = terminal
        else:
            e = self.evaluation(position, agent, feats)
            outcome = self.outcome_model(e)
        cost = float(outcome @ self._out_cost) + self.eval_cost(e)
        return _Leaf(cost, outcome, e, self.ambiguity(position))

    @staticmethod
    def _terminal(
        position: Position, agent: int, history: HistoryKeys | None, *, exact: bool
    ) -> FloatArray | None:
        """Outcome distribution if ``position`` ends the game, else ``None``.

        ``history`` holds the positions before ``position``; two earlier
        occurrences make this the third (a claimable threefold repetition).
        ``exact`` tests for stalemate as well as mate; the cheaper check used at
        horizon leaves only looks for mate when the side to move is in check.
        """
        if (exact or in_check(position)) and not has_legal_move(position):
            if in_check(position):
                return _delta(LOSS if position.turn == agent else WIN)
            return _delta(DRAW)
        if position.halfmove_clock >= 100 or is_insufficient_material(position):
            return _delta(DRAW)
        if history is not None and history[transposition_key(position)] >= 2:
            return _delta(DRAW)
        return None

    def _components(
        self, cost: float, outcome: FloatArray, amb: float, epistemic: float, future: float = 0.0
    ) -> EFEComponents:
        return EFEComponents(
            expected_cost=cost,
            epistemic=epistemic,
            outcome_entropy=entropy(outcome),
            ambiguity=amb,
            future=future,
            include_state_information=self.params.include_state_information,
            include_parameter_information=self.params.include_parameter_information,
            epistemic_weight=self.params.epistemic_weight,
        )

    # ------------------------------------------------------------ recursion

    def evaluate(
        self, position: Position, belief: FloatArray, *, history: HistoryKeys | None = None
    ) -> list[MoveEvaluation]:
        """EFE of every candidate move at ``position`` (agent = side to move)."""
        agent = position.turn
        moves = _generate(position)
        if not moves:
            return []
        results = [
            self._g_agent(position, move, belief, self.params.horizon_plies, agent, history)
            for move in self._candidates(position, moves, agent)
        ]
        q = softmax(-self.params.gamma * np.array([r.G for r in results]))
        ranked = [
            MoveEvaluation(r.move, r.efe, r.outcome, r.evaluation, r.reply_entropy, float(p))
            for r, p in zip(results, q, strict=True)
        ]
        ranked.sort(key=lambda r: (r.G, r.move.uci()))
        return ranked

    def _candidates(self, position: Position, moves: list[Move], agent: int) -> list[Move]:
        limit = self.params.candidate_limit
        if not limit or len(moves) <= limit:
            return moves
        return self._ranked(position, moves, agent)[:limit]

    def _ranked(self, position: Position, moves: list[Move], agent: int) -> list[Move]:
        scores = {m: -self.evaluation(push(position, m), agent) for m in moves}
        return sorted(moves, key=lambda m: (scores[m], m.uci()))

    def _g_agent(
        self,
        position: Position,
        move: Move,
        belief: FloatArray,
        plies: int,
        agent: int,
        history: HistoryKeys | None,
    ) -> MoveEvaluation:
        after = push(position, move)
        terminal = self._terminal(after, agent, history, exact=True)
        if terminal is not None or plies <= 1:
            leaf = self._leaf(after, agent, terminal)
            efe = self._components(leaf.cost, leaf.outcome, leaf.ambiguity, 0.0)
            return MoveEvaluation(move, efe, leaf.outcome, leaf.evaluation)
        return self._g_opponent(move, after, belief, plies - 1, agent, _extend(history, after))

    def _g_opponent(
        self,
        move: Move,
        position: Position,
        belief: FloatArray,
        plies: int,
        agent: int,
        history: HistoryKeys | None,
    ) -> MoveEvaluation:
        replies = _generate(position)
        children = [push(position, r) for r in replies]
        feats = np.stack([features(child) for child in children])
        lik = self.params.types.likelihood(feats, position.turn)
        mixture = belief @ lik
        info_gain = mutual_information(belief, lik)
        h_reply = entropy(mixture)
        if plies <= 1:
            cost = amb = e_mean = 0.0
            outcome = np.zeros(3)
            for i, child in enumerate(children):
                term = self._terminal(child, agent, history, exact=False)
                leaf = self._leaf(child, agent, term, feats[i])
                w = mixture[i]
                cost += w * leaf.cost
                amb += w * leaf.ambiguity
                e_mean += w * leaf.evaluation
                outcome += w * leaf.outcome
            efe = self._components(cost, outcome, amb, info_gain)
            return MoveEvaluation(move, efe, outcome, e_mean, h_reply)
        order = np.argsort(-mixture, kind="stable")[: self.params.reply_beam]
        weights = mixture[order] / mixture[order].sum()
        future = e_mean = 0.0
        outcome = np.zeros(3)
        for w, i in zip(weights, order, strict=True):
            posterior = (
                bayes_update(belief, lik[:, i]) if self.params.anticipate_beliefs else belief
            )
            # The reply consumed one ply: the agent's continuation has plies - 1 left.
            g_star, o_star, e_star = self._agent_node(
                children[i], posterior, plies - 1, agent, history
            )
            future += w * g_star
            outcome += w * o_star
            e_mean += w * e_star
        efe = EFEComponents(
            0.0,
            info_gain,
            future=future,
            include_state_information=self.params.include_state_information,
            include_parameter_information=self.params.include_parameter_information,
            epistemic_weight=self.params.epistemic_weight,
        )
        return MoveEvaluation(move, efe, outcome, e_mean, h_reply)

    def _agent_node(
        self,
        position: Position,
        belief: FloatArray,
        plies: int,
        agent: int,
        history: HistoryKeys | None,
    ) -> tuple[float, FloatArray, float]:
        """Expected EFE of the agent's own continuation, ``sum_u Q(u) G(u)``.

        ``history`` excludes ``position``; it is added before recursing.
        """
        terminal = self._terminal(position, agent, history, exact=True)
        if terminal is not None:
            leaf = self._leaf(position, agent, terminal)
            return leaf.cost, leaf.outcome, leaf.evaluation
        history = _extend(history, position)
        moves = self._ranked(position, _generate(position), agent)[: self.params.beam_width]
        evals = [self._g_agent(position, m, belief, plies, agent, history) for m in moves]
        g = np.array([e.G for e in evals])
        q = softmax(-self.params.gamma * g)
        outcome = np.zeros(3)
        for qi, e in zip(q, evals, strict=True):
            outcome += qi * e.outcome
        evaluation = float(sum(qi * e.evaluation for qi, e in zip(q, evals, strict=True)))
        return float(q @ g), outcome, evaluation


# Legal-move generations made by planners in this process (read by
# gnn_chess.rating.compute; counting does not change any value).
_GENERATIONS = [0]


def generation_count() -> int:
    """Number of legal-move generations planners have made in this process."""
    return _GENERATIONS[0]


def _generate(position: Position) -> list[Move]:
    _GENERATIONS[0] += 1
    return legal_moves(position)


def _delta(index: int) -> FloatArray:
    out = np.zeros(3)
    out[index] = 1.0
    return out


def _extend(history: HistoryKeys | None, position: Position) -> HistoryKeys | None:
    if history is None:
        return None
    extended = history.copy()
    extended[transposition_key(position)] += 1
    return extended
