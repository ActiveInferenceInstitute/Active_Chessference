"""E9: reply identification and opponent typing from noisy board readings (M10)."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import numpy as np

from gnn_chess.experiments import Experiment, Result, table

NOISE_LEVELS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4)

if TYPE_CHECKING:
    from gnn_chess.aif.opponent import OpponentTypes
    from gnn_chess.oracle.board import Move, Position

Step = tuple["Position", "Move", tuple[int, ...]]


def _episodes(types: OpponentTypes, quick: bool) -> list[tuple[int, list[Step]]]:
    from gnn_chess.oracle.game import Game
    from gnn_chess.play.agents import RandomAgent, TypedOpponent

    games, plies, kinds = (1, 16, (0, 1)) if quick else (3, 30, (0, 1, 2, 3))
    episodes = []
    for k in kinds:
        for g in range(games):
            game = Game()
            me = RandomAgent(seed=300 + g)
            opponent = TypedOpponent(types, k, seed=400 + 10 * k + g)
            steps: list[Step] = []
            while game.ply() < plies and game.outcome(claim_draws=True) is None:
                if game.turn == 0:
                    game.push(me.select_move(game))
                    continue
                before = game.position
                move = opponent.select_move(game)
                game.push(move)
                steps.append((before, move, game.position.board))
            episodes.append((k, steps))
    return episodes


def run(quick: bool) -> Result:
    from gnn_chess.models import load
    from gnn_chess.perception.binding import MODEL, bind_perception, perception_noise
    from gnn_chess.perception.camera import confusion_matrix, observe
    from gnn_chess.perception.inference import infer_reply, naive_decode

    spec = load(MODEL)
    params = bind_perception(spec)
    declared = perception_noise(spec)
    if not np.array_equal(params.A_sq, confusion_matrix(declared)):
        raise ValueError("bound A_sq is not the camera model at the declared noise")
    types = params.types
    prior = params.D_type
    episodes = _episodes(types, quick)
    rows = []
    for noise in NOISE_LEVELS:
        a_sq = confusion_matrix(noise)
        moves = naive_ok = naive_exact = model_ok = 0
        naive_mass, model_mass = [], []
        for index, (k, steps) in enumerate(episodes):
            rng = random.Random(f"{noise}-{index}")
            b_model = prior.copy()
            b_naive = prior.copy()
            for before, move, board in steps:
                obs = observe(board, a_sq, rng)
                inference = infer_reply(before, obs, a_sq, types, b_model)
                b_model = inference.type_posterior
                model_ok += inference.map_reply() == move
                reply, exact = naive_decode(before, obs, a_sq)
                naive_ok += reply == move
                naive_exact += exact
                column = inference.likelihood[:, inference.replies.index(reply)]
                b_naive = b_naive * column / float(b_naive @ column)
                moves += 1
            naive_mass.append(float(b_naive[k]))
            model_mass.append(float(b_model[k]))
        rows.append(
            {
                "noise": noise,
                "opponent_moves": moves,
                "naive_accuracy": round(naive_ok / moves, 4),
                "naive_exact_decodes": round(naive_exact / moves, 4),
                "model_accuracy": round(model_ok / moves, 4),
                "naive_mean_posterior_true_type": round(float(np.mean(naive_mass)), 4),
                "model_mean_posterior_true_type": round(float(np.mean(model_mass)), 4),
            }
        )
    return {"declared_noise": declared, "episodes": len(episodes), "rows": rows}


def render(result: Result) -> list[str]:
    body = [
        [
            r["noise"],
            r["opponent_moves"],
            r["naive_exact_decodes"],
            r["naive_accuracy"],
            r["model_accuracy"],
            r["naive_mean_posterior_true_type"],
            r["model_mean_posterior_true_type"],
        ]
        for r in result["rows"]
    ]
    return [
        f"{result['episodes']} seeded games against typed opponents. At each noise level the "
        "same noisy readings feed both methods. The M10 document declares noise "
        f"{result['declared_noise']}; the other levels use the same camera function.",
        "",
        *table(
            [
                "Noise",
                "Opponent moves",
                "Naive exact decodes",
                "Naive reply accuracy",
                "Model reply accuracy",
                "Naive posterior on true type",
                "Model posterior on true type",
            ],
            body,
            "rrrrrrr",
        ),
        "",
        "Naive: decode each square by maximum likelihood, then take the nearest legal reply.",
        "Model: the exact posterior over the oracle's legal replies, with the opponent-type",
        "update marginalised over the reply.",
    ]


EXPERIMENT = Experiment("E9", "Perception: noisy board readings (M10)", run, render, order=9)
