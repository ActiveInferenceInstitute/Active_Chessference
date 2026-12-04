"""Declared player configurations for rated tournaments.

Every player is a name plus a factory and the planner settings it uses, so a
rating can be traced to an exact configuration. GNN players are bound from the
packaged, digest-verified GNN documents; only the declared planner hints (or,
for the ablations, the declared A1/E6 variants) differ.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from gnn_chess.play.agents import ChessAgent

Factory = Callable[[int], ChessAgent]


@dataclass(frozen=True)
class PlayerSpec:
    name: str
    group: str  # baseline | typed | gnn-depth | gnn-family | gnn-ablation
    description: str
    factory: Factory = field(repr=False, compare=False)
    settings: dict[str, Any] = field(default_factory=dict, compare=False)
    horizon: int | None = None

    def build(self, seed: int) -> ChessAgent:
        agent = self.factory(seed)
        agent.name = self.name
        return agent


def _random(seed: int) -> ChessAgent:
    from gnn_chess.play.agents import RandomAgent

    return RandomAgent(seed)


def _greedy(seed: int) -> ChessAgent:
    from gnn_chess.play.agents import GreedyMaterialAgent

    return GreedyMaterialAgent(seed)


def _typed(index: int, shrinkage: float = 0.0) -> Factory:
    """A sampler of one declared type; ``shrinkage`` > 0 uses the E17 shrunk types."""

    def build(seed: int) -> ChessAgent:
        from gnn_chess.gnn.binding import bind_full_board
        from gnn_chess.models import load
        from gnn_chess.play.agents import TypedOpponent

        types = bind_full_board(load("full_board_m5")).types.shrunk(shrinkage)
        return TypedOpponent(types, index, seed=seed)

    return build


def _gnn(horizon: int, beam: int = 4, reply: int = 4) -> Factory:
    def build(seed: int) -> ChessAgent:
        from gnn_chess.aif.agent import GNNChessAgent

        return GNNChessAgent.from_model(
            horizon_plies=horizon, beam_width=beam, reply_beam=reply, seed=seed
        )

    return build


def _meta(seed: int) -> ChessAgent:
    from gnn_chess.gnn.cognition import meta_agent

    return meta_agent("efe")


def _hierarchical(seed: int) -> ChessAgent:
    from gnn_chess.gnn.cognition import hierarchical_agent

    return hierarchical_agent()


def _tom(seed: int) -> ChessAgent:
    from gnn_chess.gnn.cognition import tom_agent

    return tom_agent()


def _kl8(seed: int) -> ChessAgent:
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.gnn.binding import bind_full_board
    from gnn_chess.models import load

    declared = bind_full_board(load("full_board_m5"))
    params = replace(
        declared, C_eval=np.zeros_like(declared.C_eval), include_state_information=True
    )
    return GNNChessAgent(params=params)


def _no_epistemic(seed: int) -> ChessAgent:
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.gnn.binding import bind_full_board
    from gnn_chess.models import load

    params = replace(bind_full_board(load("full_board_m5")), include_parameter_information=False)
    return GNNChessAgent(params=params)


def _declared_variant(horizon: int, beam: int, reply: int, **overrides: Any) -> Factory:
    """The bound full-board model with declared planner settings and named overrides.

    ``lambda_eval`` re-derives the evaluation preference exactly as the
    generator does (``C_eval = lambda_eval * eval_bins``); ``type_shrinkage``
    replaces the declared opponent types by
    :meth:`~gnn_chess.aif.opponent.OpponentTypes.shrunk` (E17); every other key
    is a :class:`~gnn_chess.aif.planner.FullBoardParams` field.
    """

    def build(seed: int) -> ChessAgent:
        from gnn_chess.aif.agent import GNNChessAgent
        from gnn_chess.gnn.binding import bind_full_board
        from gnn_chess.models import load

        declared = bind_full_board(load("full_board_m5"))
        fields = dict(overrides)
        if "lambda_eval" in fields:
            fields["C_eval"] = float(fields.pop("lambda_eval")) * declared.eval_bins
        if "type_shrinkage" in fields:
            fields["types"] = declared.types.shrunk(float(fields.pop("type_shrinkage")))
        params = replace(
            declared, horizon_plies=horizon, beam_width=beam, reply_beam=reply, **fields
        )
        return GNNChessAgent(params=params)

    return build


def _slug(value: float) -> str:
    return f"{value:g}".replace(".", "")


#: Horizon x beam cells beyond E12's depth family (E14).
GRID_CELLS: tuple[tuple[int, int], ...] = ((3, 1), (3, 2), (3, 8), (4, 1), (4, 4))
#: Weights of the opponent-type information gain (declared 1; E12 has 0 as gnn-noepi).
EPISTEMIC_WEIGHTS: tuple[float, ...] = (4.0, 16.0, 64.0)
#: Slopes of the evaluation-readout log preference, per pawn (declared 0.3).
LAMBDA_EVALS: tuple[float, ...] = (0.0, 1.0, 3.0)
#: Precisions over the agent's own future choices at horizon 3, beams 2/2 (declared 16).
GAMMAS: tuple[float, ...] = (0.0, 64.0)
#: Depth x epistemic-weight cells beyond E12 and E14, (horizon, weight), beams 4/4 (E16).
DEPTH_EPISTEMIC: tuple[tuple[int, float], ...] = ((1, 0.0), (1, 16.0), (3, 0.0), (3, 16.0))
#: Depth x evaluation-preference cells beyond E12 and E14, (horizon, slope), beams 4/4 (E16).
DEPTH_PRAGMATIC: tuple[tuple[int, float], ...] = ((1, 0.0), (1, 3.0), (3, 0.0), (3, 3.0))
#: Depth x future-choice precision cells beyond E14, (horizon, gamma), beams 2/2 (E16).
DEPTH_GAMMAS: tuple[tuple[int, float], ...] = ((4, 0.0),)

TYPE_INDEX = {"materialist": 1, "positional": 2, "tactician": 3}

#: E17: shrinkage s of the typed hypotheses' weights toward their mean (0 = declared).
TYPE_SHRINKAGES: tuple[float, ...] = (0.0, 0.5, 0.8, 0.95)
#: E17: weights of the opponent-type information gain at each shrinkage (declared 1).
PROBING_WEIGHTS: tuple[float, ...] = (0.0, 1.0, 4.0, 16.0)


def probing_agent(shrinkage: float, weight: float) -> str:
    """E17 agent name: horizon 2 with matched shrunk types and weight ``weight``."""
    return f"gnn-h2-shr{_slug(shrinkage)}-epi{_slug(weight)}"


def probing_opponent(type_name: str, shrinkage: float) -> str:
    """E17 opponent name: a sampler of one type of the shrunk model."""
    return f"typed-{type_name}-shr{_slug(shrinkage)}"


PLAYERS: tuple[PlayerSpec, ...] = (
    PlayerSpec("random", "baseline", "uniform random legal mover", _random),
    PlayerSpec("greedy", "baseline", "one-ply material maximiser", _greedy),
    *(
        PlayerSpec(
            f"typed-{name}",
            "typed",
            f"samples moves from the declared {name} type (beta 3)",
            _typed(index),
            {"type": name},
        )
        for name, index in TYPE_INDEX.items()
    ),
    PlayerSpec(
        "gnn-h1",
        "gnn-depth",
        "full-board agent, horizon 1",
        _gnn(1),
        {"horizon_plies": 1},
        horizon=1,
    ),
    PlayerSpec(
        "gnn-h2",
        "gnn-depth",
        "full-board agent, horizon 2 (packaged default)",
        _gnn(2),
        {"horizon_plies": 2},
        horizon=2,
    ),
    PlayerSpec(
        "gnn-h3",
        "gnn-depth",
        "full-board agent, horizon 3, beams 4/4",
        _gnn(3, 4, 4),
        {"horizon_plies": 3, "beam_width": 4, "reply_beam": 4},
        horizon=3,
    ),
    PlayerSpec(
        "gnn-h4",
        "gnn-depth",
        "full-board agent, horizon 4, beams 2/2",
        _gnn(4, 2, 2),
        {"horizon_plies": 4, "beam_width": 2, "reply_beam": 2},
        horizon=4,
    ),
    PlayerSpec(
        "gnn-meta",
        "gnn-family",
        "M7: horizon 2, buys a horizon-3 search by EFE",
        _meta,
        {"shallow": "horizon 2", "deep": "M7 declared (horizon 3, beams 4/4)"},
    ),
    PlayerSpec(
        "gnn-hier",
        "gnn-family",
        "M8: plan level above the horizon-2 planner",
        _hierarchical,
        {"horizon_plies": 2},
    ),
    PlayerSpec(
        "gnn-tom",
        "gnn-family",
        "M11: adds the mirror type (theory of mind, depth 1)",
        _tom,
        {"horizon_plies": 2},
    ),
    PlayerSpec(
        "gnn-kl8",
        "gnn-ablation",
        "A1 variant: KL risk, C = +-8, no evaluation readout",
        _kl8,
        {"horizon_plies": 2, "objective": "kl_c8"},
    ),
    PlayerSpec(
        "gnn-noepi",
        "gnn-ablation",
        "E6 ablation: no opponent-type information gain",
        _no_epistemic,
        {"horizon_plies": 2, "parameter_information_gain": "excluded"},
    ),
    *(
        PlayerSpec(
            f"gnn-h{h}-b{b}",
            "gnn-grid",
            f"full-board agent, horizon {h}, beams {b}/{b} (E14 grid)",
            _gnn(h, b, b),
            {"horizon_plies": h, "beam_width": b, "reply_beam": b},
            horizon=h,
        )
        for h, b in GRID_CELLS
    ),
    *(
        PlayerSpec(
            f"gnn-h2-epi{_slug(w)}",
            "gnn-epistemic",
            f"horizon 2, opponent-type information gain weighted {w:g} (declared 1)",
            _declared_variant(2, 4, 4, epistemic_weight=w),
            {"horizon_plies": 2, "epistemic_weight": w},
            horizon=2,
        )
        for w in EPISTEMIC_WEIGHTS
    ),
    *(
        PlayerSpec(
            f"gnn-h2-lam{_slug(lam)}",
            "gnn-pragmatic",
            f"horizon 2, evaluation preference {lam:g} per pawn (declared 0.3)",
            _declared_variant(2, 4, 4, lambda_eval=lam),
            {"horizon_plies": 2, "lambda_eval": lam},
            horizon=2,
        )
        for lam in LAMBDA_EVALS
    ),
    *(
        PlayerSpec(
            f"gnn-h3b2-gam{_slug(g)}",
            "gnn-sophistication",
            f"horizon 3, beams 2/2, precision {g:g} over its own future choices (declared 16)",
            _declared_variant(3, 2, 2, gamma=g),
            {"horizon_plies": 3, "beam_width": 2, "reply_beam": 2, "gamma": g},
            horizon=3,
        )
        for g in GAMMAS
    ),
    PlayerSpec(
        "gnn-h4-static",
        "gnn-sophistication",
        "horizon 4, beams 2/2, type belief held fixed inside the plan",
        _declared_variant(4, 2, 2, anticipate_beliefs=False),
        {"horizon_plies": 4, "beam_width": 2, "reply_beam": 2, "anticipate_beliefs": False},
        horizon=4,
    ),
    *(
        PlayerSpec(
            probing_agent(s, w),
            "gnn-probing",
            f"horizon 2, type weights shrunk {s:g} toward their mean, "
            f"information gain weighted {w:g} (E17)",
            _declared_variant(2, 4, 4, epistemic_weight=w, type_shrinkage=s),
            {"horizon_plies": 2, "epistemic_weight": w, "type_shrinkage": s},
            horizon=2,
        )
        for s in TYPE_SHRINKAGES
        for w in PROBING_WEIGHTS
    ),
    *(
        PlayerSpec(
            probing_opponent(name, s),
            "typed-probing",
            f"samples moves from the {name} type, weights shrunk {s:g} toward the mean (E17)",
            _typed(index, s),
            {"type": name, "type_shrinkage": s},
        )
        for s in TYPE_SHRINKAGES
        for name, index in (("uniform", 0), *TYPE_INDEX.items())
    ),
    *(
        PlayerSpec(
            f"gnn-h{h}-epi{_slug(w)}",
            "gnn-depth-epistemic",
            f"horizon {h}, beams 4/4, opponent-type information gain weighted {w:g} "
            "(declared 1; E16)",
            _declared_variant(h, 4, 4, epistemic_weight=w),
            {"horizon_plies": h, "beam_width": 4, "reply_beam": 4, "epistemic_weight": w},
            horizon=h,
        )
        for h, w in DEPTH_EPISTEMIC
    ),
    *(
        PlayerSpec(
            f"gnn-h{h}-lam{_slug(lam)}",
            "gnn-depth-pragmatic",
            f"horizon {h}, beams 4/4, evaluation preference {lam:g} per pawn (declared 0.3; E16)",
            _declared_variant(h, 4, 4, lambda_eval=lam),
            {"horizon_plies": h, "beam_width": 4, "reply_beam": 4, "lambda_eval": lam},
            horizon=h,
        )
        for h, lam in DEPTH_PRAGMATIC
    ),
    *(
        PlayerSpec(
            f"gnn-h{h}-gam{_slug(g)}",
            "gnn-depth-sophistication",
            f"horizon {h}, beams 2/2, precision {g:g} over its own future choices "
            "(declared 16; E16)",
            _declared_variant(h, 2, 2, gamma=g),
            {"horizon_plies": h, "beam_width": 2, "reply_beam": 2, "gamma": g},
            horizon=h,
        )
        for h, g in DEPTH_GAMMAS
    ),
)

BY_NAME = {p.name: p for p in PLAYERS}
DEPTH_FAMILY = tuple(p.name for p in PLAYERS if p.group == "gnn-depth")
