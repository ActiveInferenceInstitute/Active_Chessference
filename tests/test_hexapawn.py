"""M0 Hexapawn: rules, solution and the exact GNN agent (spec E1)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from gnn_chess.aif.agent import HexapawnAgent
from gnn_chess.aif.exact import plan
from gnn_chess.generate.hexapawn import boltzmann_opponent, derive, uniform_opponent
from gnn_chess.variants import hexapawn as hx


def test_state_space_and_solution() -> None:
    states = hx.reachable_states()
    assert len(states) == 135
    assert sum(1 for s in states if hx.winner(s) is None) == 70
    # Hexapawn is a win for the second player (Black).
    assert hx.solve(hx.START) == hx.BLACK
    assert hx.winning_moves(hx.START) == []


def test_every_complete_game_ends_with_a_winner() -> None:
    games = list(hx.iter_games())
    assert games and all(len(g) <= 12 for g in games)


@pytest.mark.parametrize("agent", [hx.WHITE, hx.BLACK])
def test_derived_model_is_stochastic_and_masked(agent: int) -> None:
    model = derive(agent)
    assert np.allclose(model.B_f0.sum(axis=0), 1.0)
    assert np.allclose(model.A_m1.sum(axis=0), 1.0)
    assert np.isclose(model.D_f0.sum(), 1.0)
    for i, state in enumerate(model.states):
        assert model.legal_mask[i].sum() == len(hx.legal_moves(state))
        # An illegal slot leads to FORFEIT with certainty.
        for slot in range(len(hx.legal_moves(state)), model.num_actions):
            assert model.B_f0[-1, i, slot] == 1.0


@pytest.mark.parametrize("agent", [hx.WHITE, hx.BLACK])
@pytest.mark.parametrize("beta", [0.0, float("inf")])
def test_minimax_limit(agent: int, beta: float) -> None:
    """With high precision the minimum-EFE move preserves every forced win."""
    opponent = uniform_opponent if beta == 0.0 else boltzmann_opponent(beta)
    model = derive(agent, opponent)
    exact = plan(
        [model.A_m0, model.A_m1],
        model.B_f0,
        [model.C_m0, model.C_m1],
        model.E,
        model.legal_mask,
        horizon=model.horizon,
        gamma=64.0,
    )
    for state in model.states:
        if hx.solve(state) == agent:
            move = model.slot_move(state, exact.best(0, model.state_index(state)))
            assert move in hx.winning_moves(state), state.key()


def _play(agent: HexapawnAgent, opponent: object, seed: int) -> int:
    rng = random.Random(seed)
    state, step = hx.START, 0
    while hx.winner(state) is None:
        if state.turn == agent.model.agent:
            state = hx.push(state, agent.select_move(state, step))
            step += 1
        else:
            moves, probs = zip(*opponent(state), strict=True)  # type: ignore[operator]
            state = hx.push(state, rng.choices(moves, probs)[0])
    result = hx.winner(state)
    assert result is not None
    return result


def test_gnn_black_agent_always_wins() -> None:
    agent = HexapawnAgent.from_model(hx.BLACK)
    perfect = boltzmann_opponent(float("inf"))
    for seed in range(60):
        assert _play(agent, uniform_opponent, seed) == hx.BLACK
        assert _play(agent, perfect, seed) == hx.BLACK


def test_gnn_white_agent_cannot_beat_perfect_black() -> None:
    agent = HexapawnAgent.from_model(hx.WHITE)
    perfect = boltzmann_opponent(float("inf"))
    assert all(_play(agent, perfect, seed) == hx.BLACK for seed in range(30))
    wins = sum(_play(agent, uniform_opponent, seed) == hx.WHITE for seed in range(200))
    assert wins > 100  # measured 86% in development; the bound only guards regressions


def test_illegal_moves_are_refused() -> None:
    with pytest.raises(ValueError):
        hx.push(hx.START, hx.HexMove(0, 6))
