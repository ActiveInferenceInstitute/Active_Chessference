"""E8: blind KRK Kriegspiel (M9) — EFE agent vs its no-epistemic ablation vs random attempts."""

from __future__ import annotations

import random

import numpy as np

from gnn_chess.experiments import Experiment, Result, table

MAX_WHITE_MOVES = 60
SEED_BASE = 2000  # pilot seeds used to choose the declared constants were 1000-1019


def run(quick: bool) -> Result:
    from gnn_chess.kriegspiel.agent import RandomAttemptAgent
    from gnn_chess.kriegspiel.binding import MODEL, agent_from_model, bind_kriegspiel
    from gnn_chess.kriegspiel.game import DEFENDERS, play, random_start
    from gnn_chess.models import load

    games = 3 if quick else 30
    defenders = ("uniform",) if quick else ("uniform", "capturing")
    p_capture = bind_kriegspiel(load(MODEL)).p_capture
    agents = {
        "efe": agent_from_model(),
        "no-epistemic": agent_from_model(include_epistemic=False),
    }
    rows: Result = {}
    for defender in defenders:
        for label in (*agents, "random"):
            outcomes = {"checkmate": 0, "stalemate": 0, "rook_captured": 0, "unfinished": 0}
            to_mate: list[int] = []
            illegal: list[int] = []
            worst_turn = 0
            min_mass = 1.0
            for g in range(games):
                agent = agents[label] if label in agents else RandomAttemptAgent(seed=g)
                start = random_start(random.Random(SEED_BASE + g))
                record = play(
                    agent,
                    start,
                    DEFENDERS[defender],
                    p_capture=p_capture,
                    seed=g,
                    max_white_moves=MAX_WHITE_MOVES,
                )
                outcomes[record.result] += 1
                if record.result == "checkmate":
                    to_mate.append(record.white_moves)
                illegal.append(record.illegal_attempts)
                worst_turn = max(worst_turn, record.max_attempts_in_a_turn)
                min_mass = min(min_mass, *record.true_mass)
            rows[f"{label}|{defender}"] = {
                "agent": label,
                "defender": defender,
                "games": games,
                **outcomes,
                "mean_white_moves_to_mate": round(float(np.mean(to_mate)), 1) if to_mate else None,
                "mean_illegal_attempts": round(float(np.mean(illegal)), 2),
                "max_attempts_in_a_turn": worst_turn,
                "min_belief_on_true_square": round(min_mass, 6),
            }
    return {"max_white_moves": MAX_WHITE_MOVES, "seed_base": SEED_BASE, "rows": rows}


def render(result: Result) -> list[str]:
    body = [
        [
            r["agent"],
            r["defender"],
            r["games"],
            r["checkmate"],
            r["stalemate"],
            r["rook_captured"],
            r["unfinished"],
            r["mean_white_moves_to_mate"] if r["mean_white_moves_to_mate"] else "—",
            r["mean_illegal_attempts"],
            r["min_belief_on_true_square"],
        ]
        for r in result["rows"].values()
    ]
    return [
        f"White (king and rook) cannot see the Black king; start positions are seeded from "
        f"{result['seed_base']}, disjoint from the pilot seeds used to choose the declared "
        f"preference constants. Games stop after {result['max_white_moves']} White moves.",
        "",
        *table(
            [
                "White agent",
                "Defender",
                "Games",
                "Mate",
                "Stalemate",
                "Rook lost",
                "Unfinished",
                "Mean moves to mate",
                "Mean illegal attempts",
                "Min belief on true square",
            ],
            body,
            "llrrrrrrrr",
        ),
        "",
        "The last column is the smallest probability the exact filter gave the king's true",
        "square at the start of any White turn; it stays positive because the declared",
        "defender model keeps every legal move in its support.",
    ]


EXPERIMENT = Experiment("E8", "Blind KRK Kriegspiel (M9)", run, render, order=8)
