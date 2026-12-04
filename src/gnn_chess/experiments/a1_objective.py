"""A1: ablation of the full-board objective (the two KL-risk failure modes).

Four variants of the declared full-board model, differing only in the EFE
form and the outcome-preference scale:

* ``kl_c2``: KL risk (state information included), outcome C = (-2, 0, 2), no
  evaluation readout preference (C_eval flat);
* ``kl_c8``: as ``kl_c2`` with C = (-8, 0, 8);
* ``cost_c8``: expected cost (state information excluded), C = (-8, 0, 8), no
  evaluation readout preference;
* ``declared``: the committed document (expected cost, C = (-8, 0, 8), linear
  evaluation readout preference).

Each variant picks a move in two diagnostic positions (a mate in one and a
hanging queen) and plays seeded games from a won K+Q+R vs K position against a
random mover; the receipt records the chosen moves, KL values and conversion.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from gnn_chess.experiments import Experiment, Result, table

POSITIONS = {
    "mate_in_one": ("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "Ra8#"),
    "hanging_queen": ("rnb1kbnr/pppp1ppp/8/4p1q1/3P4/2N5/PPP1PPPP/R1BQKBNR w KQkq - 0 3", "Bxg5"),
}
CONVERSION_FEN = "4k3/8/8/8/8/8/8/R2QK3 w Q - 0 1"


def _variants() -> dict[str, object]:
    from gnn_chess.gnn.binding import bind_full_board
    from gnn_chess.models import load

    declared = bind_full_board(load("full_board_m5"))
    flat = np.zeros_like(declared.C_eval)
    return {
        "kl_c2": replace(
            declared, C_out=np.array([-2.0, 0.0, 2.0]), C_eval=flat, include_state_information=True
        ),
        "kl_c8": replace(declared, C_eval=flat, include_state_information=True),
        "cost_c8": replace(declared, C_eval=flat),
        "declared": declared,
    }


def run(quick: bool) -> Result:
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.aif.efe import kl, softmax
    from gnn_chess.oracle import Game, from_fen, san
    from gnn_chess.play.agents import RandomAgent
    from gnn_chess.play.match import play_game

    variants = _variants()
    seeds = 1 if quick else 4
    max_plies = 60 if quick else 150
    choices: dict[str, dict[str, Result]] = {}
    conversion: dict[str, Result] = {}
    for name, params in variants.items():
        agent = GNNChessAgent(params=params, name=name)  # type: ignore[arg-type]
        choices[name] = {}
        for key, (fen, expected) in POSITIONS.items():
            agent.reset()
            game = Game.from_position(from_fen(fen))
            move = agent.select_move(game)
            chosen = agent.decisions[-1].chosen()
            choices[name][key] = {
                "san": san(game.position, move),
                "expected": expected,
                "correct": san(game.position, move) == expected,
                "G": round(chosen.G, 6),
                "epistemic": round(chosen.efe.epistemic, 6),
            }
        wins = 0
        plies: list[int] = []
        for seed in range(seeds):
            record = play_game(
                agent, RandomAgent(seed), start=from_fen(CONVERSION_FEN), max_plies=max_plies
            )
            wins += record.outcome is not None and record.outcome.winner == 0
            plies.append(record.plies)
        conversion[name] = {
            "games": seeds,
            "mates": wins,
            "mean_plies": float(np.mean(plies)),
            "ply_cap": max_plies,
        }
    c2 = softmax([-2.0, 0.0, 2.0])
    c8 = softmax([-8.0, 0.0, 8.0])
    certain = np.array([0.0, 0.0, 1.0])
    likely = np.array([0.0136, 0.0109, 0.9755])
    analytic = {
        "kl_certain_win_c2": round(kl(certain, c2), 4),
        "kl_975_win_c2": round(kl(likely, c2), 4),
        "kl_certain_win_c8": round(kl(certain, c8), 6),
        "kl_975_win_c8": round(kl(likely, c8), 4),
        "p_draw_target_c2": round(float(c2[1]), 4),
        "likely_win_probability": float(likely[2]),
    }
    return {
        "choices": choices,
        "conversion": conversion,
        "analytic": analytic,
        "conversion_fen": CONVERSION_FEN,
    }


def render(result: Result) -> list[str]:
    rows = []
    for name, by_position in result["choices"].items():
        conv = result["conversion"][name]
        rows.append(
            [
                name,
                by_position["mate_in_one"]["san"],
                by_position["hanging_queen"]["san"],
                f"{conv['mates']}/{conv['games']}",
                conv["mean_plies"],
            ]
        )
    a = result["analytic"]
    return [
        *table(
            [
                "Variant",
                "Mate-in-one choice (Ra8#)",
                "Hanging-queen choice (Bxg5)",
                f"Mates vs random from `{result['conversion_fen']}`",
                "Mean plies",
            ],
            rows,
            "lllrr",
        ),
        "",
        f"KL risk against softmax(-2, 0, 2): certain win {a['kl_certain_win_c2']} nats, 97.55% "
        f"win {a['kl_975_win_c2']} nats (the target puts {a['p_draw_target_c2']} on a draw). "
        f"Against softmax(-8, 0, 8): {a['kl_certain_win_c8']} and {a['kl_975_win_c8']} nats.",
    ]


EXPERIMENT = Experiment("A1", "Objective ablation: KL risk vs expected cost", run, render, order=6)
