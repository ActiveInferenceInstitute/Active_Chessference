"""E5: opponent-type identification by the full-board agent (M6)."""

from __future__ import annotations

import numpy as np

from gnn_chess.experiments import Experiment, Result, table

PLIES = 40


def run(quick: bool) -> Result:
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.play.agents import TypedOpponent
    from gnn_chess.play.match import play_game

    seeds = 2 if quick else 8
    agent = GNNChessAgent.from_model()
    rows: dict[str, Result] = {}
    for k, name in enumerate(agent.type_names):
        correct, mass, first_correct = 0, [], []
        for seed in range(seeds):
            opponent = TypedOpponent(agent.params.types, k, seed=100 + seed)
            play_game(agent, opponent, max_plies=PLIES)
            correct += int(np.argmax(agent.belief)) == k
            mass.append(float(agent.belief[k]))
            modes = [int(np.argmax(o.posterior)) == k for o in agent.observations]
            # time to identify: first opponent move after which the mode stays correct
            stable = next((i + 1 for i in range(len(modes)) if all(modes[i:])), len(modes) + 1)
            first_correct.append(stable)
        rows[name] = {
            "games": seeds,
            "mode_correct": correct,
            "mean_posterior_true_type": round(float(np.mean(mass)), 4),
            "median_moves_to_identify": float(np.median(first_correct)),
        }
    return {"plies_per_game": PLIES, "types": rows}


def render(result: Result) -> list[str]:
    body = [
        [
            name,
            r["games"],
            r["mode_correct"],
            r["mean_posterior_true_type"],
            r.get("median_moves_to_identify", "not measured"),
        ]
        for name, r in result["types"].items()
    ]
    return [
        f"The full-board agent (White) plays {result['plies_per_game']} plies against a "
        "synthetic opponent that samples from one declared type.",
        "",
        *table(
            [
                "True type",
                "Games",
                "Mode correct",
                "Mean posterior on true type",
                "Median opponent moves until the mode stays correct",
            ],
            body,
        ),
    ]


EXPERIMENT = Experiment("E5", "Opponent-type identification (M6)", run, render, order=5)
