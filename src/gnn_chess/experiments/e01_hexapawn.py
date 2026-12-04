"""E1: exact Hexapawn agents (M0) against uniform and perfect opponents."""

from __future__ import annotations

import random

from gnn_chess.experiments import Experiment, Result, table


def run(quick: bool) -> Result:
    from gnn_chess.aif.agent import HexapawnAgent
    from gnn_chess.generate.hexapawn import boltzmann_opponent, uniform_opponent
    from gnn_chess.variants import hexapawn as hx

    games = 50 if quick else 500
    opponents = {"uniform": uniform_opponent, "perfect": boltzmann_opponent(float("inf"))}
    rows: dict[str, dict[str, int]] = {}
    for color in (hx.WHITE, hx.BLACK):
        agent = HexapawnAgent.from_model(color)
        for name, policy in opponents.items():
            rng = random.Random(0)
            wins = 0
            for _ in range(games):
                state, step = hx.START, 0
                while hx.winner(state) is None:
                    if state.turn == color:
                        state = hx.push(state, agent.select_move(state, step))
                        step += 1
                    else:
                        moves, probs = zip(*policy(state), strict=True)
                        state = hx.push(state, rng.choices(moves, probs)[0])
                wins += hx.winner(state) == color
            rows[f"{('white', 'black')[color]}_vs_{name}"] = {"games": games, "wins": wins}
    states = hx.reachable_states()
    live = [st for st in states if hx.winner(st) is None]
    return {
        **rows,
        "state_space": {
            "reachable": len(states),
            "nonterminal": len(live),
            "white_to_move": sum(1 for st in live if st.turn == hx.WHITE),
            "black_to_move": sum(1 for st in live if st.turn == hx.BLACK),
        },
    }


def render(result: Result) -> list[str]:
    body = [
        [*key.split("_vs_"), row["games"], row["wins"]]
        for key, row in result.items()
        if "_vs_" in key
    ]
    return [
        *table(["Agent", "Opponent", "Games", "Wins"], body, "llrr"),
        "",
        "Hexapawn is a second-player win; a perfect Black never loses, so the white",
        "agent's zero against the perfect opponent is the theoretical value.",
    ]


EXPERIMENT = Experiment("E1", "Hexapawn exact agents (M0)", run, render, order=1)
