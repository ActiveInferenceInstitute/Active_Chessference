"""M9 blind KRK Kriegspiel: rules vs the oracle, exact belief, agent, GNN binding."""

from __future__ import annotations

import random

import numpy as np
import pytest

from gnn_chess.aif.efe import mutual_information
from gnn_chess.kriegspiel.agent import RandomAttemptAgent, box_area
from gnn_chess.kriegspiel.belief import (
    correct,
    initial_belief,
    predict,
    response_distribution,
    response_map,
)
from gnn_chess.kriegspiel.binding import MODEL, agent_from_model, conformance_kriegspiel
from gnn_chess.kriegspiel.game import DEFENDERS, play, random_start
from gnn_chess.kriegspiel.rules import (
    Attempt,
    Response,
    apply,
    attempts,
    black_moves,
    is_legal,
    respond,
    to_position,
    white_to_move_valid,
)
from gnn_chess.models import load, model_bytes
from gnn_chess.oracle.board import in_check, legal_moves, push
from gnn_chess.oracle.game import CHECKMATE, STALEMATE, position_outcome


def _positions(count: int, seed: int) -> list[tuple[int, int, int]]:
    rng = random.Random(seed)
    return [random_start(rng) for _ in range(count)]


def _differential(count: int, seed: int) -> None:
    for wk, wr, bk in _positions(count, seed):
        position = to_position(wk, wr, bk)
        legal = {m.uci() for m in legal_moves(position)}
        assert legal <= {a.uci() for a in attempts(wk, wr)}
        for attempt in attempts(wk, wr):
            assert is_legal(attempt, wk, wr, bk) == (attempt.uci() in legal)
            if attempt.uci() not in legal:
                assert respond(attempt, wk, wr, bk) == Response.ILLEGAL
                continue
            after = push(position, attempt.move())
            nwk, nwr = apply(attempt, wk, wr)
            assert sorted(m.to_square for m in legal_moves(after)) == sorted(
                black_moves(nwk, nwr, bk)
            )
            response = respond(attempt, wk, wr, bk)
            outcome = position_outcome(after)
            if outcome is not None and outcome.termination == CHECKMATE:
                assert response == Response.CHECKMATE
            elif outcome is not None and outcome.termination == STALEMATE:
                assert response == Response.STALEMATE
            elif in_check(after):
                assert response in (Response.CHECK_RANK, Response.CHECK_FILE)
            else:
                assert response == Response.SILENT


def test_rules_agree_with_the_oracle() -> None:
    _differential(300, seed=5)


@pytest.mark.slow
def test_rules_agree_with_the_oracle_many_positions() -> None:
    _differential(5000, seed=6)


def test_referee_examples() -> None:
    square = {f"{f}{r}": (r - 1) * 8 + "abcdefgh".index(f) for f in "abcdefgh" for r in range(1, 9)}
    wk, wr = square["g6"], square["a1"]
    mate = Attempt("R", wr, square["a8"])
    assert respond(mate, wk, wr, square["h8"]) == Response.CHECKMATE
    assert respond(mate, wk, wr, square["a5"]) == Response.ILLEGAL  # rook path blocked
    file_check = Attempt("R", wr, square["e1"])
    assert respond(file_check, wk, wr, square["e4"]) == Response.CHECK_FILE
    rank_check = Attempt("R", wr, square["a4"])
    assert respond(rank_check, wk, wr, square["d4"]) == Response.CHECK_RANK
    assert respond(Attempt("K", wk, square["g7"]), wk, wr, square["h8"]) == Response.ILLEGAL


def test_a_stalemate_is_announced_as_the_oracle_says() -> None:
    found = 0
    for wk, wr, bk in _positions(4000, seed=9):
        for attempt in attempts(wk, wr):
            if respond(attempt, wk, wr, bk) == Response.STALEMATE:
                outcome = position_outcome(push(to_position(wk, wr, bk), attempt.move()))
                assert outcome is not None and outcome.termination == STALEMATE
                found += 1
    assert found > 0


def test_belief_correction_and_information_gain() -> None:
    wk, wr, bk = _positions(1, seed=11)[0]
    belief = initial_belief(wk, wr)
    assert np.isclose(belief.sum(), 1.0)
    assert belief[bk] > 0 and all(
        white_to_move_valid(wk, wr, s) == (belief[s] > 0) for s in range(64)
    )
    for attempt in attempts(wk, wr):
        responses = response_map(attempt, wk, wr, belief)
        q = response_distribution(responses, belief)
        # The referee is deterministic given the square, so I(square; r) = H(q).
        likelihood = np.zeros((64, len(Response)))
        for s, r in responses.items():
            likelihood[s, r] = 1.0
        support = belief > 0
        mi = mutual_information(belief[support], likelihood[support])
        assert np.isclose(mi, -(q[q > 0] * np.log(q[q > 0])).sum())
        posterior = correct(belief, responses, respond(attempt, wk, wr, bk))
        assert np.isclose(posterior.sum(), 1.0) and posterior[bk] > 0


@pytest.mark.parametrize("defender", ["uniform", "capturing"])
def test_true_square_keeps_support_and_moves_are_legal(defender: str) -> None:
    agent = agent_from_model()
    rng = random.Random(0)
    for game in range(3):
        wk, wr, bk = random_start(rng)
        belief = initial_belief(wk, wr)
        for _ in range(25):
            assert belief[bk] > 0 and np.isclose(belief.sum(), 1.0)
            tried: set[Attempt] = set()
            while True:
                attempt = agent.choose(wk, wr, belief, tried)
                assert attempt not in tried
                tried.add(attempt)
                observed = respond(attempt, wk, wr, bk)
                belief = correct(belief, response_map(attempt, wk, wr, belief), observed)
                if observed != Response.ILLEGAL:
                    break
            assert attempt.uci() in {m.uci() for m in legal_moves(to_position(wk, wr, bk))}
            wk, wr = apply(attempt, wk, wr)
            if observed in (Response.CHECKMATE, Response.STALEMATE):
                break
            nxt = DEFENDERS[defender](wk, wr, bk, random.Random(game))
            if nxt == wr:
                break
            bk = nxt
            belief, _ = predict(belief, wk, wr, agent.params.p_capture)


def test_efe_agent_beats_random_attempts_on_seeded_positions() -> None:
    """Regression guard: in quick E8 (seeds 2000-2002) EFE mated 3/3, random 0/3."""
    efe = agent_from_model()
    mates = sum(
        play(
            efe, random_start(random.Random(2000 + g)), DEFENDERS["uniform"], p_capture=0.9, seed=g
        ).result
        == "checkmate"
        for g in range(3)
    )
    randoms = sum(
        play(
            RandomAttemptAgent(g),
            random_start(random.Random(2000 + g)),
            DEFENDERS["uniform"],
            p_capture=0.9,
            seed=g,
        ).result
        == "checkmate"
        for g in range(3)
    )
    assert mates >= 2 and mates > randoms


def test_box_area() -> None:
    assert box_area(4, 9, 0) == 1 * 1  # rook b2, king a1
    assert box_area(4, 64, 0) == 64


def test_model_binds_and_passes_conformance() -> None:
    spec = load(MODEL)
    assert conformance_kriegspiel(spec) == []
    agent = agent_from_model(include_epistemic=False)
    assert agent.params.include_epistemic is False and agent.params.p_capture == 0.9
    from gnn_chess.gnn.spec import parse_gnn

    text = model_bytes(MODEL).decode()
    broken = parse_gnn(text.replace("chess:responses=illegal,", "chess:responses=no,").encode())
    assert any("responses" in p for p in conformance_kriegspiel(broken))


@pytest.mark.parametrize("seed", [2000, 7])
def test_position_tensors_agree_with_the_agent_code(seed: int) -> None:
    from gnn_chess.kriegspiel.agent import KriegspielAgent
    from gnn_chess.kriegspiel.binding import bind_kriegspiel
    from gnn_chess.kriegspiel.tensors import black_to_move_squares, tensors_at

    params = bind_kriegspiel(load(MODEL))
    wk, wr, _ = random_start(random.Random(seed))
    t = tensors_at(wk, wr, params.p_capture)
    prior = initial_belief(wk, wr)
    assert np.array_equal(t["D_f0"], prior)
    moves = attempts(wk, wr)
    assert t["A_m0"].shape == (6, 64, len(moves))
    # likelihood and transition columns are distributions where defined, blank elsewhere
    support = prior > 0
    for name in ("A_m0", "A_m4", "A_m5"):
        value = t[name].reshape(t[name].shape[0], 64, -1)  # [o, s, attempt or 1]
        assert np.array_equal(~np.isnan(value).any(axis=(0, 2)), support)
        assert np.allclose(value[:, support].sum(axis=0), 1.0)
    black = np.zeros(64, dtype=bool)
    black[black_to_move_squares(wk, wr)] = True
    for name in ("A_m1", "B_f0"):
        assert np.array_equal(~np.isnan(t[name]).any(axis=0), black)
        assert np.allclose(t[name][:, black].sum(axis=0), 1.0)
    # the referee's response distribution under the prior, attempt by attempt
    for k, attempt in enumerate(moves):
        q = response_distribution(response_map(attempt, wk, wr, prior), prior)
        assert np.allclose(np.nan_to_num(t["A_m0"][:, :, k]) @ prior, q)
        assert apply(attempt, wk, wr) == (
            int(t["B_white_king"][:, k].argmax()),
            int(t["B_white_rook"][:, k].argmax()),
        )
    # Black's move: B_f0 and A_m1 reproduce the filter's prediction step
    belief = black / black.sum()
    silent, p_capture = predict(belief, wk, wr, params.p_capture)
    assert np.isclose(np.nan_to_num(t["A_m1"])[1] @ belief, p_capture)
    after = np.nan_to_num(t["B_f0"]) @ belief
    after[wr] = 0.0
    assert np.allclose(after / after.sum(), silent)
    # the confinement readouts give the agent's confinement cost
    agent = KriegspielAgent(params)
    readout = agent._area @ np.nan_to_num(t["A_m4"]) + agent._dist @ np.nan_to_num(t["A_m5"])
    assert np.isclose(readout @ prior, agent.confinement_cost(wk, wr, prior))
