"""E3: KRK (M3) and KQK (M4) moves-to-mate regret against optimal distance to mate."""

from __future__ import annotations

import random

import numpy as np

from gnn_chess.experiments import Experiment, Result, table


def run(quick: bool) -> Result:
    from gnn_chess.endgames.binding import _packaged_table, bind_endgame, endgame_agent
    from gnn_chess.endgames.play import Arena, play
    from gnn_chess.endgames.tablebase import MODELS
    from gnn_chess.models import load

    tables = {m: _packaged_table(m) for m in ("KQK", "KRK")}
    arena = Arena.build(tables)
    gammas = (16.0,) if quick else (0.25, 2.0, 16.0)
    models = ("tablebase_optimal", "uniform")
    count = 40 if quick else 500
    rows: list[Result] = []
    for material in ("KQK", "KRK"):
        full = bind_endgame(load(MODELS[material][0])).horizon
        horizons = (full,) if quick else (full, full // 2)
        states = endgame_agent(material).transitions.states
        sample = np.random.default_rng(31).choice(
            states, size=min(count, states.size), replace=False
        )
        for model in models:
            for gamma in gammas:
                for steps in horizons:
                    agent = endgame_agent(
                        material, defender=model, gamma=gamma, horizon_moves=steps
                    )
                    agents = {material: agent}
                    row: Result = {
                        "material": material,
                        "defender_model": model,
                        "gamma": gamma,
                        "horizon": steps,
                        "positions": int(sample.size),
                    }
                    for actual in ("tablebase_optimal", "uniform"):
                        rng = random.Random(11)
                        wins, regrets, moves = 0, [], []
                        for raw in (int(r) for r in sample):
                            game = play(
                                arena, agents, material, raw, defender=actual, rng=rng, max_moves=60
                            )
                            if game.result == "win":
                                wins += 1
                                moves.append(game.white_moves)
                                optimal = (int(tables[material].dtm[raw]) + 1) // 2
                                regrets.append(game.white_moves - optimal)
                        row[actual] = {
                            "wins": wins,
                            "mean_moves": round(float(np.mean(moves)), 3) if moves else None,
                            "mean_regret": round(float(np.mean(regrets)), 3) if regrets else None,
                            "max_regret": int(max(regrets)) if regrets else None,
                        }
                    rows.append(row)
    return {"rows": rows, "max_white_moves": 60}


def render(result: Result) -> list[str]:
    body = []
    for row in result["rows"]:
        opt, uni = row["tablebase_optimal"], row["uniform"]
        body.append(
            [
                row["material"],
                row["defender_model"].replace("_", " "),
                row["gamma"],
                row["horizon"],
                f"{opt['wins']}/{row['positions']}",
                opt["mean_regret"] if opt["mean_regret"] is not None else "—",
                opt["max_regret"] if opt["max_regret"] is not None else "—",
                f"{uni['wins']}/{row['positions']}",
                uni["mean_moves"] if uni["mean_moves"] is not None else "—",
            ]
        )
    return [
        "Seeded White-to-move positions (every one a tablebase win) are played to mate for at",
        f"most {result['max_white_moves']} White moves. Regret is White moves minus the",
        "tablebase distance to mate in moves; it is measured against the optimal defender.",
        "The defender model is what the agent's B assumes; the actual defender is who it",
        "plays. The document's own setting is the tablebase-optimal model with gamma 16 and",
        "the full horizon; the other rows are declared ablations. Mean and max regret are",
        "over the games that ended in mate.",
        "",
        *table(
            [
                "Endgame",
                "Defender model",
                "gamma",
                "Horizon (moves)",
                "Mates vs optimal",
                "Mean regret",
                "Max regret",
                "Mates vs uniform",
                "Mean moves vs uniform",
            ],
            body,
        ),
    ]


EXPERIMENT = Experiment("E3", "KRK and KQK moves-to-mate regret (M3, M4)", run, render, order=3)
