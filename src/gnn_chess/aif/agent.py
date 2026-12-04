"""GNN-specified active inference chess agents.

:class:`GNNChessAgent` acts in standard chess from the parsed full-board GNN
document; :class:`HexapawnAgent` acts in Hexapawn from the exact M0 document.
Both only ever return oracle-legal moves (GCH-PLAN-001) and break ties by the
canonical sorted-UCI order (GCH-PLAN-003).
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from gnn_chess.aif.efe import bayes_update, entropy
from gnn_chess.aif.exact import ExactPlan, plan
from gnn_chess.aif.planner import OUTCOME_NAMES, FullBoardParams, MoveEvaluation, Planner
from gnn_chess.encode.features import features
from gnn_chess.generate.hexapawn import HexapawnModel
from gnn_chess.gnn.binding import bind_full_board, bind_hexapawn
from gnn_chess.gnn.spec import GNNSpec
from gnn_chess.models import load
from gnn_chess.oracle.board import Move, Position, legal_moves, push, to_fen, transposition_key
from gnn_chess.oracle.game import Game
from gnn_chess.oracle.notation import san
from gnn_chess.variants import hexapawn as hx

FloatArray = NDArray[np.float64]
SURPRISE_THRESHOLD = 1e-3


@dataclass(frozen=True)
class Decision:
    """One move with its belief state and EFE decomposition (spec §1.3, §19)."""

    ply: int
    fen_before: str
    move: Move
    san: str
    belief: FloatArray
    evaluations: tuple[MoveEvaluation, ...]

    def chosen(self) -> MoveEvaluation:
        return next(e for e in self.evaluations if e.move == self.move)

    def comment(self, type_names: tuple[str, ...], top: int = 3) -> str:
        """PGN comment: chosen EFE terms, outcome forecast, type posterior, alternatives."""
        chosen = self.chosen()
        e = chosen.efe
        forecast = " ".join(
            f"{name}={p:.2f}" for name, p in zip(OUTCOME_NAMES, chosen.outcome, strict=True)
        )
        types = " ".join(f"{name}={p:.2f}" for name, p in zip(type_names, self.belief, strict=True))
        alternatives = ", ".join(
            f"{ev.move.uci()} G={ev.G:.3f}" for ev in self.evaluations[:top] if ev.move != self.move
        )
        return (
            f"G={chosen.G:.3f} cost={e.expected_cost:.3f} epistemic={e.epistemic:.3f} "
            f"future={e.future:.3f} risk={e.risk:.3f} ambiguity={e.ambiguity:.3f}; "
            f"eval={chosen.evaluation:+.2f}; outcome {forecast}; "
            f"opponent {types}; alternatives {alternatives}"
        )


@dataclass(frozen=True)
class OpponentObservation:
    ply: int
    move: Move
    likelihood: FloatArray
    posterior: FloatArray
    surprise: bool


@dataclass
class GNNChessAgent:
    """Full-board agent: EFE planning plus Bayesian opponent-type inference."""

    params: FullBoardParams
    spec_sha256: str = ""
    selection: str = "map"
    seed: int = 0
    name: str = "gnn"
    belief: FloatArray = field(init=False)
    decisions: list[Decision] = field(default_factory=list, init=False)
    observations: list[OpponentObservation] = field(default_factory=list, init=False)
    _planner: Planner = field(init=False, repr=False)
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.selection not in ("map", "sample"):
            raise ValueError("selection must be 'map' or 'sample'")
        self._planner = Planner(self.params)
        self.reset()

    @classmethod
    def from_spec(
        cls,
        spec: GNNSpec,
        *,
        horizon_plies: int | None = None,
        beam_width: int | None = None,
        reply_beam: int | None = None,
        candidate_limit: int | None = None,
        selection: str = "map",
        seed: int = 0,
        name: str = "gnn",
    ) -> GNNChessAgent:
        """Bind the agent from a parsed document; planner hints may be overridden."""
        overrides = {
            key: value
            for key, value in (
                ("horizon_plies", horizon_plies),
                ("beam_width", beam_width),
                ("reply_beam", reply_beam),
                ("candidate_limit", candidate_limit),
            )
            if value is not None
        }
        params = bind_full_board(spec, **overrides)
        return cls(
            params=params, spec_sha256=spec.sha256, selection=selection, seed=seed, name=name
        )

    @classmethod
    def from_model(
        cls,
        model: str = "full_board_m5",
        *,
        horizon_plies: int | None = None,
        beam_width: int | None = None,
        reply_beam: int | None = None,
        candidate_limit: int | None = None,
        selection: str = "map",
        seed: int = 0,
        name: str = "gnn",
    ) -> GNNChessAgent:
        """Bind the agent from a packaged, digest-verified model."""
        return cls.from_spec(
            load(model),
            horizon_plies=horizon_plies,
            beam_width=beam_width,
            reply_beam=reply_beam,
            candidate_limit=candidate_limit,
            selection=selection,
            seed=seed,
            name=name,
        )

    @property
    def type_names(self) -> tuple[str, ...]:
        return self.params.types.names

    def rebind(self, params: FullBoardParams) -> None:
        """Swap planner parameters (e.g. a level-3 plan's W_eval) keeping beliefs."""
        self.params = params
        self._planner = Planner(params)

    def reset(self) -> None:
        self.belief = self.params.D_type.copy()
        self.decisions = []
        self.observations = []
        self._rng = random.Random(self.seed)

    def evaluate(self, game: Game) -> list[MoveEvaluation]:
        history: Counter[tuple[tuple[int, ...], int, int, int]] = Counter(
            transposition_key(p) for p in game.positions
        )
        return self._planner.evaluate(game.position, self.belief, history=history)

    def select_move(self, game: Game) -> Move:
        evaluations = self.evaluate(game)
        if not evaluations:
            raise ValueError("no legal move: the game is over")
        if self.selection == "map":
            choice = evaluations[0].move
        else:
            weights = [e.probability for e in evaluations]
            choice = self._rng.choices([e.move for e in evaluations], weights)[0]
        legal = legal_moves(game.position)
        if choice not in legal:  # defensive: the planner only proposes legal moves
            raise RuntimeError(f"planner proposed illegal move {choice.uci()}")
        self.decisions.append(
            Decision(
                ply=game.ply(),
                fen_before=to_fen(game.position),
                move=choice,
                san=san(game.position, choice, legal=legal),
                belief=self.belief.copy(),
                evaluations=tuple(evaluations),
            )
        )
        return choice

    def observe(self, before: Position, move: Move, ply: int = -1) -> OpponentObservation:
        """Update the opponent-type posterior from an observed opponent move."""
        replies = legal_moves(before)
        if move not in replies:
            raise ValueError(f"observed illegal opponent move {move.uci()}")
        feats = np.stack([features(push(before, r)) for r in replies])
        lik = self.params.types.likelihood(feats, before.turn)
        column = lik[:, replies.index(move)]
        posterior = bayes_update(self.belief, column)
        record = OpponentObservation(
            ply=ply,
            move=move,
            likelihood=column,
            posterior=posterior,
            surprise=bool(column.max() < SURPRISE_THRESHOLD),
        )
        self.belief = posterior
        self.observations.append(record)
        return record

    def belief_entropy(self) -> float:
        return entropy(self.belief)


@dataclass
class HexapawnAgent:
    """Exact sophisticated-inference agent bound from an M0 GNN document."""

    model: HexapawnModel
    gamma: float = 16.0
    plan: ExactPlan = field(init=False)

    def __post_init__(self) -> None:
        m = self.model
        self.plan = plan(
            [m.A_m0, m.A_m1],
            m.B_f0,
            [m.C_m0, m.C_m1],
            m.E,
            m.legal_mask,
            horizon=m.horizon,
            gamma=self.gamma,
        )

    @classmethod
    def from_spec(cls, spec: GNNSpec, gamma: float = 16.0) -> HexapawnAgent:
        return cls(bind_hexapawn(spec), gamma)

    @classmethod
    def from_model(cls, color: int, gamma: float = 16.0) -> HexapawnAgent:
        name = "hexapawn_m0_white" if color == hx.WHITE else "hexapawn_m0_black"
        return cls.from_spec(load(name), gamma)

    def select_move(self, state: hx.HexState, step: int) -> hx.HexMove:
        index = self.model.state_index(state)
        slot = self.plan.best(min(step, self.model.horizon - 1), index)
        return self.model.slot_move(state, slot)
