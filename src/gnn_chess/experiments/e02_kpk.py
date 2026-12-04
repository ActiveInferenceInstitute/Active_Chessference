"""E2: KPK (M2) result class against the tablebase, playing through promotion."""

from __future__ import annotations

import random

import numpy as np

from gnn_chess.experiments import Experiment, Result, table


def run(quick: bool) -> Result:
    from gnn_chess.endgames.binding import _packaged_table, endgame_agent
    from gnn_chess.endgames.play import Arena, play

    tables = {m: _packaged_table(m) for m in ("KQK", "KRK", "KPK")}
    arena = Arena.build(tables)
    agents = {m: endgame_agent(m) for m in tables}
    states = agents["KPK"].transitions.states
    count = 60 if quick else 2000
    sample = np.random.default_rng(2026).choice(states, size=min(count, states.size), replace=False)
    out: Result = {"positions": int(sample.size), "max_white_moves": 100}
    for defender in ("tablebase_optimal", "uniform"):
        rng = random.Random(7)
        won = converted = drawn = drawn_won = agree = 0
        regrets: list[int] = []
        promotions: dict[str, int] = {}
        for raw in (int(r) for r in sample):
            truth_win = int(tables["KPK"].wdl[raw]) == 1
            game = play(arena, agents, "KPK", raw, defender=defender, rng=rng, max_moves=100)
            agent_win = game.result == "win"
            agree += agent_win == truth_win
            if game.promoted_to:
                promotions[game.promoted_to] = promotions.get(game.promoted_to, 0) + 1
            if truth_win:
                won += 1
                converted += agent_win
                if agent_win and defender == "tablebase_optimal":
                    regrets.append(game.white_moves - (int(tables["KPK"].dtm[raw]) + 1) // 2)
            else:
                drawn += 1
                drawn_won += agent_win
        out[defender] = {
            "won_positions": won,
            "converted": converted,
            "drawn_positions": drawn,
            "won_from_drawn": drawn_won,
            "result_class_agreement": agree,
            "promotions": dict(sorted(promotions.items())),
            "mean_regret_moves": round(float(np.mean(regrets)), 3) if regrets else None,
            "max_regret_moves": int(max(regrets)) if regrets else None,
        }
    return out


def render(result: Result) -> list[str]:
    rows = []
    for defender in ("tablebase_optimal", "uniform"):
        r = result[defender]
        rows.append(
            [
                defender.replace("_", " "),
                r["won_positions"],
                r["converted"],
                r["drawn_positions"],
                r["won_from_drawn"],
                f"{r['result_class_agreement']}/{result['positions']}",
                r["mean_regret_moves"] if r["mean_regret_moves"] is not None else "—",
                r["max_regret_moves"] if r["max_regret_moves"] is not None else "—",
            ]
        )
    return [
        f"The M2 agent plays {result['positions']} seeded canonical KPK positions (White to",
        "move) to mate, handing over to the M4 (KQK) or M3 (KRK) agent after promotion, for at",
        f"most {result['max_white_moves']} White moves. Result class is win versus not-win; a",
        "drawn position never ends because the fifty-move rule is ignored. Regret is White",
        "moves to mate minus the tablebase distance to mate through promotion (optimal",
        "defender only). Class agreement is meaningful against the optimal defender only:",
        "the tablebase class assumes optimal defence, and a uniform defender loses drawn",
        "positions.",
        "",
        *table(
            [
                "Actual defender",
                "Won positions",
                "Converted",
                "Drawn positions",
                "Won from drawn",
                "Class agreement",
                "Mean regret (moves)",
                "Max regret",
            ],
            rows,
        ),
    ]


EXPERIMENT = Experiment("E2", "KPK result class against the tablebase (M2)", run, render, order=2)
