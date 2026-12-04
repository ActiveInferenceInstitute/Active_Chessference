"""E1m: the Gardner minichess GNN agent (M1) against baseline movers."""

from __future__ import annotations

import time

import numpy as np

from gnn_chess.experiments import Experiment, Result, table


def run(quick: bool) -> Result:
    from gnn_chess.aif.minichess_agent import MinichessAgent
    from gnn_chess.play.minichess import GreedyMiniAgent, RandomMiniAgent, play_mini_game
    from gnn_chess.variants import minichess as mc

    games = 2 if quick else 10
    agent = MinichessAgent.from_model()
    report: Result = {"perft": [mc.perft(mc.start(), d) for d in range(1, 5)]}
    illegal = total = 0
    for label, factory in (("random", RandomMiniAgent), ("greedy-material", GreedyMiniAgent)):
        tally = {"win": 0, "draw": 0, "loss": 0, "unfinished": 0}
        plies: list[int] = []
        seconds = 0.0
        for index in range(games):
            opponent = factory(index)
            agent_white = index % 2 == 0
            start = time.perf_counter()
            pair = (agent, opponent) if agent_white else (opponent, agent)
            record = play_mini_game(*pair, max_plies=150)
            seconds += time.perf_counter() - start
            replay = mc.MiniGame()
            for text in record.moves:
                try:
                    replay.push(mc.move_from_uci(mc.GARDNER, text))
                except ValueError:
                    illegal += 1
                    break
            total += record.plies
            plies.append(record.plies)
            if record.outcome is None:
                tally["unfinished"] += 1
            elif record.outcome.winner is None:
                tally["draw"] += 1
            else:
                tally["win" if (record.outcome.winner == 0) == agent_white else "loss"] += 1
        report[label] = {
            "games": games,
            **tally,
            "mean_plies": round(float(np.mean(plies)), 1),
            "seconds_per_agent_move": round(seconds / max(sum(plies) / 2, 1), 4),
        }
    report["illegal_moves"] = illegal
    report["plies_checked"] = total
    return report


def render(result: Result) -> list[str]:
    rows = [
        [
            label,
            r["games"],
            r["win"],
            r["draw"],
            r["loss"],
            r["unfinished"],
            r["mean_plies"],
            r["seconds_per_agent_move"],
        ]
        for label, r in result.items()
        if isinstance(r, dict)
    ]
    perft = ", ".join(str(x) for x in result["perft"])
    return [
        f"Gardner 5x5 start-position perft, depths 1-4: {perft} (self-computed; cross-checked "
        "against an independent naive generator in `tests/test_minichess.py`).",
        "",
        "Colours alternate; the fifty-move rule and threefold repetition are adjudicated;",
        "unfinished games hit 150 plies.",
        "",
        *table(
            [
                "Opponent",
                "Games",
                "Win",
                "Draw",
                "Loss",
                "Unfinished",
                "Mean plies",
                "Game wall s per agent move",
            ],
            rows,
        ),
        "",
        f"Illegal moves: {result['illegal_moves']} in {result['plies_checked']} plies, each "
        "replayed through the minichess oracle.",
    ]


EXPERIMENT = Experiment("E1m", "Gardner minichess agent (M1)", run, render, order=1.5)
