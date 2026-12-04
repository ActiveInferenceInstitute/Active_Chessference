"""Full-board agent: legality, tactics, opponent inference, explanations (spec §10, §12)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from gnn_chess.aif.agent import GNNChessAgent
from gnn_chess.aif.planner import Planner
from gnn_chess.oracle import Game, from_fen, san
from gnn_chess.oracle.board import Move, legal_moves, push, transposition_key
from gnn_chess.oracle.pgn import read_pgn, write_pgn
from gnn_chess.play.agents import GreedyMaterialAgent, RandomAgent, TypedOpponent
from gnn_chess.play.match import play_game


@pytest.fixture(scope="module")
def agent() -> GNNChessAgent:
    return GNNChessAgent.from_model()


@pytest.mark.parametrize(
    ("fen", "expected"),
    [
        ("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "Ra8#"),
        ("rnb1kbnr/pppp1ppp/8/4p1q1/3P4/2N5/PPP1PPPP/R1BQKBNR w KQkq - 0 3", "Bxg5"),
        ("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "Qxf7#"),
        ("6k1/8/8/8/8/8/r5PP/7K b - - 0 1", "Ra1#"),
    ],
)
def test_tactics(agent: GNNChessAgent, fen: str, expected: str) -> None:
    agent.reset()
    game = Game.from_position(from_fen(fen))
    move = agent.select_move(game)
    assert san(game.position, move) == expected


def test_avoids_stalemating_a_lone_king(agent: GNNChessAgent) -> None:
    agent.reset()
    game = Game.from_position(from_fen("7k/8/6K1/8/8/8/8/5Q2 w - - 0 1"))
    move = agent.select_move(game)
    assert san(game.position, move) != "Qf7"  # stalemate
    assert agent.decisions[-1].chosen().outcome[2] > 0.9


def test_evaluations_are_decomposed_and_ranked(agent: GNNChessAgent) -> None:
    agent.reset()
    evaluations = agent.evaluate(Game())
    assert len(evaluations) == 20
    g = [e.G for e in evaluations]
    assert g == sorted(g)
    assert np.isclose(sum(e.probability for e in evaluations), 1.0)
    for e in evaluations:
        assert e.efe.total == pytest.approx(e.efe.expected_cost - e.efe.epistemic + e.efe.future)
        assert e.efe.epistemic >= 0 and e.efe.ambiguity == 0.0
        assert np.isclose(e.outcome.sum(), 1.0)


def test_repetition_is_scored_as_a_draw(agent: GNNChessAgent) -> None:
    planner = Planner(agent.params)
    position = from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 1")
    after = push(position, Move.from_uci("a1a2"))
    history = Counter({transposition_key(after): 2})
    terminal = planner._terminal(after, 0, history, exact=True)
    assert terminal is not None and terminal[1] == 1.0


def test_opponent_posterior_updates_by_bayes(agent: GNNChessAgent) -> None:
    agent.reset()
    before = push(
        from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"), Move.from_uci("e2e4")
    )
    prior = agent.belief.copy()
    record = agent.observe(before, Move.from_uci("e7e5"))
    expected = prior * record.likelihood
    assert np.allclose(agent.belief, expected / expected.sum())
    with pytest.raises(ValueError):
        agent.observe(before, Move.from_uci("e2e4"))


def test_short_game_is_legal_and_annotated(agent: GNNChessAgent) -> None:
    record = play_game(agent, RandomAgent(3), max_plies=30)
    moves = record.pgn.root.mainline_moves()
    game = Game()
    for move in moves:
        assert move in legal_moves(game.position)
        game.push(move)
    text = write_pgn(record.pgn)
    assert "G=" in text and "epistemic=" in text
    assert read_pgn(text).root.mainline_moves() == moves


@pytest.mark.slow
def test_beats_random_and_greedy_baselines(agent: GNNChessAgent) -> None:
    for seed in range(3):
        assert play_game(agent, RandomAgent(seed), max_plies=200).result == "1-0"
    assert play_game(GreedyMaterialAgent(5), agent, max_plies=200).result == "0-1"


@pytest.mark.slow
@pytest.mark.parametrize("type_index", [0, 1, 3])
def test_identifies_synthetic_opponent_type(agent: GNNChessAgent, type_index: int) -> None:
    """E5: against a typed opponent the posterior mode is the true type."""
    opponent = TypedOpponent(agent.params.types, type_index, seed=7)
    play_game(agent, opponent, max_plies=40)
    assert int(np.argmax(agent.belief)) == type_index


@pytest.mark.slow
def test_deeper_horizon_runs_and_stays_legal() -> None:
    deep = GNNChessAgent.from_model(horizon_plies=3, beam_width=2, reply_beam=2)
    game = Game()
    for _ in range(4):
        move = deep.select_move(game)
        assert move in legal_moves(game.position)
        game.push(move)
        game.push(RandomAgent(1).select_move(game))
