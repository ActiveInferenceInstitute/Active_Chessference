"""Rules-generic EFE planner: the full-board recursion over a ``GameRules`` protocol.

``gnn_chess.aif.planner.Planner`` is written against the standard oracle. This
module states the same bounded sophisticated-inference recursion against a small
protocol, so any rule set that supplies legal moves, successors, features and
termination tests can be planned with the declared model parameters
(``FullBoardParams``). ``StandardRules`` wraps the standard oracle; the test
suite checks that ``GenericPlanner(StandardRules(), p)`` reproduces
``Planner(p)`` value for value, which is the evidence that the protocol is
faithful. ``MinichessRules`` wraps the W x H engine used by family M1.

The objective, the declared ``state_information_gain`` switch and the claim
boundaries are exactly those of ``planner.py`` (see ``docs/theory.md``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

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
from gnn_chess.aif.planner import DRAW, LOSS, WIN, FullBoardParams
from gnn_chess.encode.features import features as standard_features
from gnn_chess.oracle import board as oracle
from gnn_chess.oracle.board import Move, Position
from gnn_chess.variants import minichess as mc

FloatArray = NDArray[np.float64]


class GameRules[P, M](Protocol):
    """What the planner needs from a rule set (positions ``P``, moves ``M``)."""

    def legal_moves(self, position: P) -> list[M]: ...
    def push(self, position: P, move: M) -> P: ...
    def features(self, position: P) -> FloatArray: ...
    def turn(self, position: P) -> int: ...
    def board(self, position: P) -> Sequence[int]: ...
    def in_check(self, position: P) -> bool: ...
    def has_legal_move(self, position: P) -> bool: ...
    def rule_draw(self, position: P) -> bool: ...
    def key(self, position: P) -> Hashable: ...
    def uci(self, move: M) -> str: ...


@dataclass(frozen=True)
class GenericEvaluation[M]:
    move: M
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


History = Counter[Hashable]


@dataclass
class GenericPlanner[P, M]:
    rules: GameRules[P, M]
    params: FullBoardParams
    _square_entropy: FloatArray = field(init=False, repr=False)
    _out_cost: FloatArray = field(init=False, repr=False)
    _eval_cost: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        a = self.params.A_sq
        self._square_entropy = np.array([entropy(a[:, v]) for v in range(13)])
        self._out_cost = -log_softmax(self.params.C_out)
        self._eval_cost = -log_softmax(self.params.C_eval)

    # -------------------------------------------------------------- preferences

    def evaluation(self, position: P, agent: int, feats: FloatArray | None = None) -> float:
        f = self.rules.features(position) if feats is None else feats
        return float(self.params.W_eval @ f) * (1.0 if agent == 0 else -1.0)

    def outcome_model(self, e: float) -> FloatArray:
        k, band = self.params.k_eval, self.params.draw_band
        p_win = 1.0 / (1.0 + np.exp(-k * (e - band)))
        p_loss = 1.0 / (1.0 + np.exp(-k * (-e - band)))
        return np.array([p_loss, max(0.0, 1.0 - p_win - p_loss), p_win])

    def eval_cost(self, e: float) -> float:
        bins = self.params.eval_bins
        return float(np.interp(np.clip(e, bins[0], bins[-1]), bins, self._eval_cost))

    def ambiguity(self, position: P) -> float:
        return float(sum(self._square_entropy[code] for code in self.rules.board(position)))

    def _leaf(
        self, position: P, agent: int, terminal: FloatArray | None, feats: FloatArray | None = None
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

    def _terminal(
        self, position: P, agent: int, history: History | None, *, exact: bool
    ) -> FloatArray | None:
        rules = self.rules
        if (exact or rules.in_check(position)) and not rules.has_legal_move(position):
            if rules.in_check(position):
                return _delta(LOSS if rules.turn(position) == agent else WIN)
            return _delta(DRAW)
        if rules.rule_draw(position):
            return _delta(DRAW)
        if history is not None and history[rules.key(position)] >= 2:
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

    # ---------------------------------------------------------------- recursion

    def evaluate(
        self, position: P, belief: FloatArray, *, history: History | None = None
    ) -> list[GenericEvaluation[M]]:
        agent = self.rules.turn(position)
        moves = self.rules.legal_moves(position)
        if not moves:
            return []
        results = [
            self._g_agent(position, move, belief, self.params.horizon_plies, agent, history)
            for move in self._candidates(position, moves, agent)
        ]
        q = softmax(-self.params.gamma * np.array([r.G for r in results]))
        ranked = [
            GenericEvaluation(r.move, r.efe, r.outcome, r.evaluation, r.reply_entropy, float(p))
            for r, p in zip(results, q, strict=True)
        ]
        ranked.sort(key=lambda r: (r.G, self.rules.uci(r.move)))
        return ranked

    def _candidates(self, position: P, moves: list[M], agent: int) -> list[M]:
        limit = self.params.candidate_limit
        if not limit or len(moves) <= limit:
            return moves
        return self._ranked(position, moves, agent)[:limit]

    def _ranked(self, position: P, moves: list[M], agent: int) -> list[M]:
        scores = {
            self.rules.uci(m): -self.evaluation(self.rules.push(position, m), agent) for m in moves
        }
        return sorted(moves, key=lambda m: (scores[self.rules.uci(m)], self.rules.uci(m)))

    def _g_agent(
        self,
        position: P,
        move: M,
        belief: FloatArray,
        plies: int,
        agent: int,
        history: History | None,
    ) -> GenericEvaluation[M]:
        after = self.rules.push(position, move)
        terminal = self._terminal(after, agent, history, exact=True)
        if terminal is not None or plies <= 1:
            leaf = self._leaf(after, agent, terminal)
            efe = self._components(leaf.cost, leaf.outcome, leaf.ambiguity, 0.0)
            return GenericEvaluation(move, efe, leaf.outcome, leaf.evaluation)
        return self._g_opponent(
            move, after, belief, plies - 1, agent, _extend(self.rules, history, after)
        )

    def _g_opponent(
        self,
        move: M,
        position: P,
        belief: FloatArray,
        plies: int,
        agent: int,
        history: History | None,
    ) -> GenericEvaluation[M]:
        rules = self.rules
        replies = rules.legal_moves(position)
        children = [rules.push(position, r) for r in replies]
        feats = np.stack([rules.features(child) for child in children])
        lik = self.params.types.likelihood(feats, rules.turn(position))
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
            return GenericEvaluation(move, efe, outcome, e_mean, h_reply)
        order = np.argsort(-mixture, kind="stable")[: self.params.reply_beam]
        weights = mixture[order] / mixture[order].sum()
        future = e_mean = 0.0
        outcome = np.zeros(3)
        for w, i in zip(weights, order, strict=True):
            posterior = (
                bayes_update(belief, lik[:, i]) if self.params.anticipate_beliefs else belief
            )
            # The opponent's reply consumes one ply of the remaining horizon.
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
        return GenericEvaluation(move, efe, outcome, e_mean, h_reply)

    def _agent_node(
        self, position: P, belief: FloatArray, plies: int, agent: int, history: History | None
    ) -> tuple[float, FloatArray, float]:
        terminal = self._terminal(position, agent, history, exact=True)
        if terminal is not None:
            leaf = self._leaf(position, agent, terminal)
            return leaf.cost, leaf.outcome, leaf.evaluation
        history = _extend(self.rules, history, position)
        moves = self._ranked(position, self.rules.legal_moves(position), agent)[
            : self.params.beam_width
        ]
        evals = [self._g_agent(position, m, belief, plies, agent, history) for m in moves]
        g = np.array([e.G for e in evals])
        q = softmax(-self.params.gamma * g)
        outcome = np.zeros(3)
        for qi, e in zip(q, evals, strict=True):
            outcome += qi * e.outcome
        evaluation = float(sum(qi * e.evaluation for qi, e in zip(q, evals, strict=True)))
        return float(q @ g), outcome, evaluation


def _delta(index: int) -> FloatArray:
    out = np.zeros(3)
    out[index] = 1.0
    return out


def _extend[P, M](rules: GameRules[P, M], history: History | None, position: P) -> History | None:
    if history is None:
        return None
    extended = history.copy()
    extended[rules.key(position)] += 1
    return extended


# ------------------------------------------------------------------- adapters


class StandardRules:
    """The standard oracle behind the ``GameRules`` protocol."""

    def legal_moves(self, position: Position) -> list[Move]:
        return oracle.legal_moves(position)

    def push(self, position: Position, move: Move) -> Position:
        return oracle.push(position, move)

    def features(self, position: Position) -> FloatArray:
        return standard_features(position)

    def turn(self, position: Position) -> int:
        return position.turn

    def board(self, position: Position) -> Sequence[int]:
        return position.board

    def in_check(self, position: Position) -> bool:
        return oracle.in_check(position)

    def has_legal_move(self, position: Position) -> bool:
        return oracle.has_legal_move(position)

    def rule_draw(self, position: Position) -> bool:
        return position.halfmove_clock >= 100 or oracle.is_insufficient_material(position)

    def key(self, position: Position) -> Hashable:
        return oracle.transposition_key(position)

    def uci(self, move: Move) -> str:
        return move.uci()


@dataclass(frozen=True)
class MinichessRules:
    """The W x H minichess engine behind the ``GameRules`` protocol."""

    variant: mc.Variant = mc.GARDNER

    def legal_moves(self, position: mc.MiniPosition) -> list[mc.MiniMove]:
        return mc.legal_moves(position)

    def push(self, position: mc.MiniPosition, move: mc.MiniMove) -> mc.MiniPosition:
        return mc.push(position, move)

    def features(self, position: mc.MiniPosition) -> FloatArray:
        return np.asarray(mc.features(position), dtype=np.float64)

    def turn(self, position: mc.MiniPosition) -> int:
        return position.turn

    def board(self, position: mc.MiniPosition) -> Sequence[int]:
        return position.board

    def in_check(self, position: mc.MiniPosition) -> bool:
        return mc.in_check(position)

    def has_legal_move(self, position: mc.MiniPosition) -> bool:
        return mc.has_legal_move(position)

    def rule_draw(self, position: mc.MiniPosition) -> bool:
        return position.halfmove_clock >= 100 or mc.is_insufficient_material(position)

    def key(self, position: mc.MiniPosition) -> Hashable:
        return mc.transposition_key(position)

    def uci(self, move: mc.MiniMove) -> str:
        return mc.uci(self.variant, move)
