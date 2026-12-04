"""B: the full-board agent against baseline movers (model-only track, SPEC §18.4)."""

from __future__ import annotations

import time

import numpy as np

from gnn_chess.experiments import Experiment, Result, table


def run(quick: bool) -> Result:
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.oracle.board import legal_moves
    from gnn_chess.oracle.game import Game
    from gnn_chess.play.agents import GreedyMaterialAgent, RandomAgent
    from gnn_chess.play.match import play_game

    games = 2 if quick else 10
    agent = GNNChessAgent.from_model()
    report: Result = {}
    illegal = total_plies = 0
    for label, factory in (("random", RandomAgent), ("greedy-material", GreedyMaterialAgent)):
        tally = {"win": 0, "draw": 0, "loss": 0, "unfinished": 0}
        plies: list[int] = []
        seconds = 0.0
        for index in range(games):
            opponent = factory(index)
            agent_white = index % 2 == 0
            start = time.perf_counter()
            pair = (agent, opponent) if agent_white else (opponent, agent)
            record = play_game(*pair, max_plies=200)
            seconds += time.perf_counter() - start
            game = Game()
            for move in record.pgn.root.mainline_moves():
                illegal += move not in legal_moves(game.position)
                game.push(move)
            total_plies += record.plies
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
            "seconds_per_agent_move": round(seconds / max(sum(plies) / 2, 1), 3),
        }
    report["illegal_moves"] = illegal
    report["plies_checked"] = total_plies
    return report


def render(result: Result) -> list[str]:
    body = [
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
    return [
        "Colours alternate; draws are claimed automatically; unfinished games hit the",
        "ply limit. No engine assistance is used. The timing column divides a game's",
        "wall time (both sides) by the agent's move count.",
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
            body,
        ),
        "",
        f"Illegal moves: {result['illegal_moves']} in {result['plies_checked']} plies, each "
        "re-checked against the rules oracle.",
    ]


EXPERIMENT = Experiment("B", "Baselines (model-only track)", run, render, order=50)
