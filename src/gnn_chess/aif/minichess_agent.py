"""Gardner minichess agent (M1), bound from the parsed minichess GNN document."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from gnn_chess.aif.efe import bayes_update
from gnn_chess.aif.generic_planner import GenericEvaluation, GenericPlanner, MinichessRules
from gnn_chess.aif.planner import FullBoardParams
from gnn_chess.gnn.minichess_binding import bind_minichess
from gnn_chess.gnn.spec import GNNSpec
from gnn_chess.models import load
from gnn_chess.variants import minichess as mc

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class MiniDecision:
    ply: int
    fen_before: str
    move: mc.MiniMove
    uci: str
    belief: FloatArray
    evaluations: tuple[GenericEvaluation[mc.MiniMove], ...]


@dataclass
class MinichessAgent:
    """EFE planning over the minichess oracle plus Bayesian opponent-type inference."""

    params: FullBoardParams
    variant: mc.Variant
    spec_sha256: str = ""
    selection: str = "map"
    seed: int = 0
    name: str = "gnn-minichess"
    belief: FloatArray = field(init=False)
    decisions: list[MiniDecision] = field(default_factory=list, init=False)
    _planner: GenericPlanner[mc.MiniPosition, mc.MiniMove] = field(init=False, repr=False)
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.selection not in ("map", "sample"):
            raise ValueError("selection must be 'map' or 'sample'")
        self._planner = GenericPlanner(MinichessRules(self.variant), self.params)
        self.reset()

    @classmethod
    def from_spec(
        cls,
        spec: GNNSpec,
        *,
        seed: int = 0,
        selection: str = "map",
        horizon_plies: int | None = None,
    ) -> MinichessAgent:
        overrides = {} if horizon_plies is None else {"horizon_plies": horizon_plies}
        params, variant = bind_minichess(spec, **overrides)
        return cls(
            params=params, variant=variant, spec_sha256=spec.sha256, seed=seed, selection=selection
        )

    @classmethod
    def from_model(cls, model: str = "minichess_gardner_m1", **kwargs: object) -> MinichessAgent:
        seed = int(str(kwargs.get("seed", 0)))
        selection = str(kwargs.get("selection", "map"))
        horizon = kwargs.get("horizon_plies")
        return cls.from_spec(
            load(model),
            seed=seed,
            selection=selection,
            horizon_plies=None if horizon is None else int(str(horizon)),
        )

    @property
    def type_names(self) -> tuple[str, ...]:
        return self.params.types.names

    def reset(self) -> None:
        self.belief = self.params.D_type.copy()
        self.decisions = []
        self._rng = random.Random(self.seed)

    def select_move(self, game: mc.MiniGame) -> mc.MiniMove:
        # A caller can replace the frozen parameters between decisions. Rebuild
        # the cached planner without resetting the learned belief or the RNG.
        if self._planner.params is not self.params:
            self._planner = GenericPlanner(MinichessRules(self.variant), self.params)
        history: Counter[object] = Counter(mc.transposition_key(p) for p in game.positions)
        evaluations = self._planner.evaluate(game.position, self.belief, history=history)
        if not evaluations:
            raise ValueError("no legal move: the game is over")
        if self.selection == "map":
            choice = evaluations[0].move
        else:
            choice = self._rng.choices(
                [e.move for e in evaluations], [e.probability for e in evaluations]
            )[0]
        if choice not in mc.legal_moves(game.position):
            raise RuntimeError("planner proposed an illegal move")
        self.decisions.append(
            MiniDecision(
                game.ply(),
                mc.to_fen(game.position),
                choice,
                mc.uci(self.variant, choice),
                self.belief.copy(),
                tuple(evaluations),
            )
        )
        return choice

    def observe(self, before: mc.MiniPosition, move: mc.MiniMove, ply: int = -1) -> FloatArray:
        replies = mc.legal_moves(before)
        if move not in replies:
            raise ValueError("observed an illegal opponent move")
        feats = np.stack([np.asarray(mc.features(mc.push(before, r))) for r in replies])
        column = self.params.types.likelihood(feats, before.turn)[:, replies.index(move)]
        self.belief = bayes_update(self.belief, column)
        return self.belief
