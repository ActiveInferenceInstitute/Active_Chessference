"""E7: hierarchy ablation — flat full-board agent vs the M8 hierarchical agent."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from gnn_chess.experiments import Experiment, Result, table
from gnn_chess.experiments._cognition_util import Timed, empty_tally, score


def run(quick: bool) -> Result:
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.aif.hierarchy import HierarchicalAgent
    from gnn_chess.gnn.cognition import hierarchical_agent
    from gnn_chess.play.agents import GreedyMaterialAgent, RandomAgent, TypedOpponent
    from gnn_chess.play.match import play_game

    reference = GNNChessAgent.from_model()
    opponents: list[tuple[str, Any]] = [("random", RandomAgent)]
    if not quick:
        opponents += [
            ("greedy-material", GreedyMaterialAgent),
            ("typed-tactician", lambda seed: TypedOpponent(reference.params.types, 3, seed=seed)),
        ]
    games = 1 if quick else 2
    max_plies = 20 if quick else 120
    out: Result = {"games_per_opponent": games, "max_plies": max_plies, "agents": {}}
    trace: list[dict[str, Any]] = []
    for label, make in (
        ("flat", lambda: GNNChessAgent.from_model(name="gnn-flat")),
        ("hierarchical", hierarchical_agent),
    ):
        timed = Timed(make())
        per_opponent: dict[str, dict[str, int]] = {}
        selections: list[int] = []
        switches = updates = 0
        for opp_name, factory in opponents:
            tally = empty_tally()
            for index in range(games):
                white = index % 2 == 0
                opponent = factory(index)
                pair = (timed, opponent) if white else (opponent, timed)
                record = play_game(*pair, max_plies=max_plies)
                tally[score(record.outcome, white)] += 1
                agent = timed.agent
                if isinstance(agent, HierarchicalAgent):
                    chosen = [r.selected for r in agent.plan_log]
                    selections += chosen
                    updates += len(chosen)
                    switches += sum(a != b for a, b in itertools.pairwise(chosen))
                    if not trace:
                        trace = [
                            {
                                "ply": r.ply,
                                "plan_belief": [round(float(x), 4) for x in r.plan_belief],
                                "selected": r.selected,
                                "observation": list(r.observation),
                            }
                            for r in agent.plan_log
                        ]
            per_opponent[opp_name] = tally
        entry: Result = {"results": per_opponent, "seconds_per_agent_move": timed.seconds_per_move}
        if label == "hierarchical":
            from gnn_chess.generate.cognition import PLANS

            counts = np.bincount(np.array(selections, dtype=int), minlength=len(PLANS))
            entry["plan_occupancy"] = {
                p: round(float(c) / max(len(selections), 1), 3)
                for p, c in zip(PLANS, counts, strict=True)
            }
            entry["plan_updates"] = updates
            entry["plan_switches"] = switches
        out["agents"][label] = entry
    out["plan_trace_first_game"] = trace
    return out


def render(result: Result) -> list[str]:
    rows = []
    for label, entry in result["agents"].items():
        for opp, t in entry["results"].items():
            rows.append(
                [
                    label,
                    opp,
                    t["win"],
                    t["draw"],
                    t["loss"],
                    t["unfinished"],
                    entry["seconds_per_agent_move"],
                ]
            )
    hier = result["agents"]["hierarchical"]
    occ = ", ".join(f"{p} {v:.0%}" for p, v in hier["plan_occupancy"].items())
    return [
        f"{result['games_per_opponent']} game(s) per opponent (colours alternate, at most "
        f"{result['max_plies']} plies) at the same level-1 horizon.",
        "",
        *table(
            ["Agent", "Opponent", "Win", "Draw", "Loss", "Unfinished", "Seconds per agent move"],
            rows,
        ),
        "",
        f"Plan selections over {hier['plan_updates']} level-3 updates: {occ}; "
        f"{hier['plan_switches']} switches.",
    ]


EXPERIMENT = Experiment("E7", "Hierarchy ablation: flat vs M8", run, render, order=7)
