"""E11: theory of mind in self-play — k = 1 (M11) against k = 0 (M5+M6) GNN agents."""

from __future__ import annotations

import random

import numpy as np

from gnn_chess.experiments import Experiment, Result, table
from gnn_chess.experiments._cognition_util import Timed, empty_tally, score
from gnn_chess.oracle.board import Position

OPENING_PLIES = 4


def _opening(seed: int) -> Position:
    from gnn_chess.oracle.board import legal_moves, push, starting_position

    rng = random.Random(seed)
    position = starting_position()
    for _ in range(OPENING_PLIES):
        position = push(position, rng.choice(legal_moves(position)))
    return position


def run(quick: bool) -> Result:
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.gnn.cognition import tom_agent
    from gnn_chess.play.agents import TypedOpponent
    from gnn_chess.play.match import play_game

    openings = 1 if quick else 2
    max_plies = 16 if quick else 120
    k1, k0 = Timed(tom_agent()), Timed(GNNChessAgent.from_model(name="gnn-k0"))
    mirror = k1.agent.type_names.index("mirror")
    tally = empty_tally()
    mirror_mass: list[float] = []
    beliefs = []
    for seed in range(openings):
        start = _opening(500 + seed)
        for k1_white in (True,) if quick else (True, False):
            pair = (k1, k0) if k1_white else (k0, k1)
            record = play_game(*pair, start=start, max_plies=max_plies)
            tally[score(record.outcome, k1_white)] += 1
            mirror_mass.append(float(k1.agent.belief[mirror]))
            beliefs.append(k1.agent.belief.copy())
    ident = []
    for seed in range(1 if quick else 2):
        agent = tom_agent()
        play_game(
            agent,
            TypedOpponent(agent.params.types, mirror, seed=700 + seed),
            max_plies=16 if quick else 30,
        )
        ident.append(float(agent.belief[mirror]))
    return {
        "games": int(sum(tally.values())),
        "k1_results": tally,
        "mean_posterior_mirror_vs_k0": round(float(np.mean(mirror_mass)), 4),
        "mean_type_posterior_vs_k0": {
            name: round(float(v), 4)
            for name, v in zip(k1.agent.type_names, np.mean(beliefs, axis=0), strict=True)
        },
        "mean_posterior_mirror_vs_synthetic_mirror": round(float(np.mean(ident)), 4),
        "seconds_per_move": {"k1": k1.seconds_per_move, "k0": k0.seconds_per_move},
        "max_plies": max_plies,
        "opening_plies": OPENING_PLIES,
    }


def render(result: Result) -> list[str]:
    r = result["k1_results"]
    posterior = ", ".join(f"{k} {v:.2f}" for k, v in result["mean_type_posterior_vs_k0"].items())
    return [
        f"{result['games']} game(s) from seeded random {result['opening_plies']}-ply openings, "
        f"both colours, at most {result['max_plies']} plies.",
        "",
        *table(
            ["k = 1 result", "Win", "Draw", "Loss", "Unfinished"],
            [["vs k = 0", r["win"], r["draw"], r["loss"], r["unfinished"]]],
        ),
        "",
        f"Mean final type posterior of the k = 1 agent against the k = 0 agent: {posterior}. "
        "Against a synthetic opponent sampling from the mirror type, the mean final posterior "
        f"on mirror is {result['mean_posterior_mirror_vs_synthetic_mirror']:.2f}. Seconds per "
        f"move: k = 1 {result['seconds_per_move']['k1']}, k = 0 "
        f"{result['seconds_per_move']['k0']}.",
    ]


EXPERIMENT = Experiment("E11", "Theory of mind in self-play (M11)", run, render, order=11)
