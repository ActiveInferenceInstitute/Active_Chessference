"""M10 perception: camera model, exact reply posterior, naive decoding, GNN binding."""

from __future__ import annotations

import random

import numpy as np
import pytest

from gnn_chess.aif.agent import GNNChessAgent
from gnn_chess.generate.perception import _replace_once
from gnn_chess.gnn.spec import parse_gnn
from gnn_chess.models import load, model_bytes
from gnn_chess.oracle.board import Move, push, starting_position
from gnn_chess.oracle.game import Game
from gnn_chess.perception.binding import MODEL, bind_perception, conformance_perception
from gnn_chess.perception.camera import confusion_matrix, observe
from gnn_chess.perception.inference import infer_reply, naive_decode
from gnn_chess.play.agents import RandomAgent, TypedOpponent


@pytest.mark.parametrize("noise", [0.0, 0.1, 0.4, 0.9])
def test_confusion_matrix_is_column_stochastic(noise: float) -> None:
    a = confusion_matrix(noise)
    assert np.allclose(a.sum(axis=0), 1.0) and np.all(a >= 0)
    assert np.allclose(np.diag(a)[1:], 1.0 - noise)


def test_noise_zero_is_the_fully_observed_board() -> None:
    assert np.array_equal(confusion_matrix(0.0), np.eye(13))
    board = starting_position().board
    assert observe(board, confusion_matrix(0.0), random.Random(1)) == board
    with pytest.raises(ValueError):
        confusion_matrix(1.0)


def test_exact_posterior_matches_the_full_board_update_without_noise() -> None:
    agent = GNNChessAgent.from_model()
    before = push(starting_position(), Move.from_uci("e2e4"))
    reply = Move.from_uci("e7e5")
    board = push(before, reply).board
    inference = infer_reply(before, board, np.eye(13), agent.params.types, agent.belief)
    assert inference.map_reply() == reply and np.isclose(inference.posterior.max(), 1.0)
    record = agent.observe(before, reply)
    assert np.allclose(inference.type_posterior, record.posterior)
    assert naive_decode(before, board, np.eye(13)) == (reply, True)


def test_type_update_marginalises_over_replies() -> None:
    agent = GNNChessAgent.from_model()
    a = confusion_matrix(0.3)
    before = push(starting_position(), Move.from_uci("d2d4"))
    obs = observe(push(before, Move.from_uci("d7d5")).board, a, random.Random(3))
    inference = infer_reply(before, obs, a, agent.params.types, agent.belief)
    evidence = np.exp(inference.log_evidence - inference.log_evidence.max())
    expected = agent.belief * (inference.likelihood @ evidence)
    assert np.allclose(inference.type_posterior, expected / expected.sum())
    joint = (agent.belief @ inference.likelihood) * evidence
    assert np.allclose(inference.posterior, joint / joint.sum())


def test_model_based_identification_beats_naive_decoding_at_high_noise() -> None:
    """Regression guard: in development at noise 0.3 the model was 0.956 vs naive 0.80."""
    agent = GNNChessAgent.from_model()
    types = agent.params.types
    a = confusion_matrix(0.3)
    rng = random.Random(7)
    model_ok = naive_ok = total = 0
    for g in range(2):
        game, me, opponent = Game(), RandomAgent(g), TypedOpponent(types, 1, seed=g)
        belief = agent.belief.copy()
        while game.ply() < 24 and game.outcome() is None:
            if game.turn == 0:
                game.push(me.select_move(game))
                continue
            before, move = game.position, opponent.select_move(game)
            game.push(move)
            obs = observe(game.position.board, a, rng)
            inference = infer_reply(before, obs, a, types, belief)
            belief = inference.type_posterior
            model_ok += inference.map_reply() == move
            naive_ok += naive_decode(before, obs, a)[0] == move
            total += 1
    assert model_ok >= naive_ok and model_ok / total >= 0.8


def test_model_binds_and_passes_conformance() -> None:
    spec = load(MODEL)
    assert conformance_perception(spec) == []
    params = bind_perception(spec)
    assert np.array_equal(params.A_sq, confusion_matrix(0.1))
    text = model_bytes(MODEL).decode()
    tampered = text.replace("chess:perception=synthetic_camera(noise=0.1)", "chess:perception=x")
    assert conformance_perception(parse_gnn(tampered.encode())) == []  # label only
    drifted = text.replace("C_m69={(-8.0,0.0,8.0)}", "C_m69={(-7.0,0.0,8.0)}")
    assert any("C_m69" in p for p in conformance_perception(parse_gnn(drifted.encode())))


def test_generator_refuses_a_changed_base() -> None:
    with pytest.raises(ValueError):
        _replace_once("abc", "x", "y")


def test_hidden_information_figures(tmp_path: pytest.TempPathFactory) -> None:
    from pathlib import Path

    from gnn_chess.viz.fig_hidden import kriegspiel_belief, perception_curves

    out = Path(str(tmp_path))
    for builder in (kriegspiel_belief, perception_curves):
        for path in builder({}, out):
            assert path.is_file() and path.stat().st_size > 1000
