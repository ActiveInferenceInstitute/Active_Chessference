"""E4: metareasoning — EFE-chosen deep queries vs always-shallow and always-deep (M7)."""

from __future__ import annotations

import time

import numpy as np

from gnn_chess.experiments import Experiment, Result, table
from gnn_chess.experiments._cognition_util import Timed, empty_tally, score

TEST_SEEDS = 1000  # disjoint from the calibration seeds (0..positions-1)


def run(quick: bool) -> Result:
    from gnn_chess.aif.metareasoning import history_of, sample_positions, shallow_gap
    from gnn_chess.gnn.cognition import meta_agent
    from gnn_chess.play.agents import GreedyMaterialAgent
    from gnn_chess.play.match import play_game

    n = 3 if quick else 30
    games = sample_positions(range(TEST_SEEDS, TEST_SEEDS + n), n)
    agent = meta_agent("efe")
    rows = []
    for game in games:
        agent.inner.reset()
        t0 = time.perf_counter()
        shallow = agent.inner.evaluate(game)
        t1 = time.perf_counter()
        deep = agent._deep.evaluate(game.position, agent.inner.belief, history=history_of(game))
        t2 = time.perf_counter()
        gap = shallow_gap(shallow)
        query, q, _terms = agent.meta.decide(gap)
        rows.append(
            {
                "gap": gap,
                "gap_bin": agent.meta.gap_bin(gap),
                "query": bool(query),
                "shallow_agrees": shallow[0].move == deep[0].move,
                "p_rank1": float(q[0]),
                "shallow_seconds": t1 - t0,
                "deep_seconds": t2 - t1,
            }
        )
    queried = np.array([r["query"] for r in rows], dtype=bool)
    agree = np.array([r["shallow_agrees"] for r in rows], dtype=bool)
    shallow_s = float(np.mean([r["shallow_seconds"] for r in rows]))
    deep_s = float(np.mean([r["deep_seconds"] for r in rows]))
    meta_agree = np.where(queried, True, agree)
    by_bin = {}
    for b in sorted({r["gap_bin"] for r in rows}):
        mask = np.array([r["gap_bin"] == b for r in rows])
        by_bin[str(b)] = {
            "positions": int(mask.sum()),
            "query_rate": round(float(queried[mask].mean()), 3),
            "shallow_agreement": round(float(agree[mask].mean()), 3),
        }
    meta_seconds = shallow_s + float(queried.mean()) * deep_s
    match_games = 1 if quick else 2
    tally = empty_tally()
    timed = Timed(meta_agent("efe"))
    queries = decisions = 0
    for index in range(match_games):
        opponent = GreedyMaterialAgent(index)
        white = index % 2 == 0
        pair = (timed, opponent) if white else (opponent, timed)
        record = play_game(*pair, max_plies=20 if quick else 120)
        tally[score(record.outcome, white)] += 1
        queries += sum(d.queried for d in timed.agent.log)
        decisions += len(timed.agent.log)
    return {
        "positions": len(rows),
        "query_rate": round(float(queried.mean()), 3),
        "agreement_with_deep": {
            "always_shallow": round(float(agree.mean()), 3),
            "efe_query": round(float(meta_agree.mean()), 3),
            "always_deep": 1.0,
        },
        "seconds_per_move": {
            "always_shallow": round(shallow_s, 3),
            "efe_query": round(meta_seconds, 3),
            "always_deep": round(shallow_s + deep_s, 3),
        },
        "by_gap_bin": by_bin,
        "match_vs_greedy": {
            "games": match_games,
            **tally,
            "query_rate": round(queries / max(decisions, 1), 3),
            "seconds_per_agent_move": timed.seconds_per_move,
        },
    }


def render(result: Result) -> list[str]:
    agree, secs = result["agreement_with_deep"], result["seconds_per_move"]
    body = [
        [policy, agree[policy], secs[policy]]
        for policy in ("always_shallow", "efe_query", "always_deep")
    ]
    bins = [
        [b, r["positions"], r["query_rate"], r["shallow_agreement"]]
        for b, r in result["by_gap_bin"].items()
    ]
    m = result["match_vs_greedy"]
    return [
        f"{result['positions']} held-out positions (seeds from {TEST_SEEDS}); the EFE policy "
        f"queried the deep search on {result['query_rate']:.0%} of them. 'Agreement' compares "
        "the move each policy plays with the deep search's choice; seconds count the "
        "shallow search plus, when queried, the deep one.",
        "",
        *table(["Policy", "Agreement with deep choice", "Seconds per move"], body),
        "",
        *table(["Gap bin", "Positions", "Query rate", "Shallow agrees with deep"], bins),
        "",
        f"Against greedy-material ({m['games']} game(s), colours alternate): {m['win']} wins, "
        f"{m['draw']} draws, {m['loss']} losses, {m['unfinished']} unfinished; deep-query "
        f"rate {m['query_rate']:.0%}; {m['seconds_per_agent_move']} s per agent move.",
    ]


EXPERIMENT = Experiment("E4", "Metareasoning: when to search deeper (M7)", run, render, order=4)
