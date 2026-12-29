"""M1 Gardner minichess: rules, perft, 8x8 differential, GNN binding and agent."""

from __future__ import annotations

import random
from dataclasses import replace

import numpy as np
import pytest

from gnn_chess.aif.generic_planner import GenericPlanner, StandardRules
from gnn_chess.aif.minichess_agent import MinichessAgent
from gnn_chess.aif.planner import Planner
from gnn_chess.generate.minichess import PERFT
from gnn_chess.gnn.binding import bind_full_board
from gnn_chess.gnn.families import check
from gnn_chess.models import load
from gnn_chess.oracle import board as ob
from gnn_chess.play.minichess import GreedyMiniAgent, RandomMiniAgent, play_mini_game
from gnn_chess.variants import minichess as mc


def _naive_perft(position: mc.MiniPosition, depth: int) -> int:
    """Independent check: generate by brute force over all from/to pairs and
    reject any move that lets the opponent capture the king next ply."""
    if depth == 0:
        return 1
    total = 0
    for move in _naive_moves(position):
        total += _naive_perft(mc.push(position, move), depth - 1)
    return total


def _naive_moves(position: mc.MiniPosition) -> list[mc.MiniMove]:
    v = position.variant
    candidates = []
    for frm in range(v.squares):
        code = position.board[frm]
        if not code or ob.color_of(code) != position.turn:
            continue
        for to in range(v.squares):
            for promo in (0, *v.promotions):
                move = mc.MiniMove(frm, to, promo)
                if _naive_pseudo(position, move):
                    candidates.append(move)
    legal = []
    for move in candidates:
        after = mc.push(position, move)
        king = after.king_square(position.turn)
        replies = [
            mc.MiniMove(f, king, p)
            for f in range(v.squares)
            if after.board[f] and ob.color_of(after.board[f]) == after.turn
            for p in (0, *v.promotions)
            if _naive_pseudo(after, mc.MiniMove(f, king, p))
        ]
        if not replies:
            legal.append(move)
    return legal


def _naive_pseudo(position: mc.MiniPosition, move: mc.MiniMove) -> bool:
    v = position.variant
    w = v.width
    frm, to, promo = move
    code = position.board[frm]
    target = position.board[to]
    if frm == to or (target and ob.color_of(target) == position.turn):
        return False
    kind = ob.kind_of(code)
    df, dr = to % w - frm % w, to // w - frm // w
    last = v.height - 1 if position.turn == ob.WHITE else 0
    if kind == ob.PAWN:
        step = 1 if position.turn == ob.WHITE else -1
        ok = (df == 0 and dr == step and not target) or (abs(df) == 1 and dr == step and target)
        return ok and ((to // w == last) == bool(promo))
    if promo:
        return False
    if kind == ob.KNIGHT:
        return {abs(df), abs(dr)} == {1, 2}
    if kind == ob.KING:
        return max(abs(df), abs(dr)) == 1
    straight, diagonal = df == 0 or dr == 0, abs(df) == abs(dr)
    if (kind == ob.ROOK and not straight) or (kind == ob.BISHOP and not diagonal):
        return False
    if kind == ob.QUEEN and not (straight or diagonal):
        return False
    sf, sr = (df > 0) - (df < 0), (dr > 0) - (dr < 0)
    f, r = frm % w + sf, frm // w + sr
    while (f, r) != (to % w, to // w):
        if position.board[r * w + f]:
            return False
        f, r = f + sf, r + sr
    return True


def test_start_position_and_rules() -> None:
    start = mc.start()
    assert mc.to_fen(start) == "rnbqk/ppppp/5/PPPPP/RNBQK w - - 0 1"
    ucis = [mc.uci(mc.GARDNER, m) for m in mc.legal_moves(start)]
    assert ucis == sorted(ucis) and len(ucis) == 7
    assert all(not u.endswith("4") or u[0] == "b" for u in ucis)  # no two-square pawn move
    with pytest.raises(ValueError):
        mc.from_fen("rnbqk/ppppp/5/PPPPP/RNBQK w K - 0 1")


def test_perft_matches_declaration_and_independent_generator() -> None:
    start = mc.start()
    for depth, expected in enumerate(PERFT[:3], 1):
        assert mc.perft(start, depth) == expected
        assert _naive_perft(start, depth) == expected


@pytest.mark.slow
def test_perft_depth_four_against_independent_generator() -> None:
    assert mc.perft(mc.start(), 4) == PERFT[3] == _naive_perft(mc.start(), 4)


def test_promotion_set_and_outcomes() -> None:
    position = mc.from_fen("k4/2P2/5/5/4K w - - 0 1")
    promos = sorted(mc.uci(mc.GARDNER, m) for m in mc.legal_moves(position) if m.promotion)
    assert promos == ["c4c5b", "c4c5n", "c4c5q", "c4c5r"]
    mate = mc.MiniGame(positions=[mc.from_fen("k4/2Q2/1K3/5/5 w - - 0 1")])
    mate.push(mc.move_from_uci(mc.GARDNER, "c4b4"))
    assert mate.outcome() == mc.MiniOutcome(mc.CHECKMATE, 0)
    stalemate = mc.MiniGame(positions=[mc.from_fen("k4/5/1Q3/5/4K w - - 0 1")])
    stalemate.push(mc.move_from_uci(mc.GARDNER, "b3c4"))
    outcome = stalemate.outcome()
    assert outcome is not None and outcome.termination == mc.STALEMATE


def test_generic_engine_matches_standard_oracle_on_8x8() -> None:
    rng = random.Random(7)
    checked = 0
    for _ in range(25):
        position = ob.starting_position()
        for _ in range(rng.randrange(1, 120)):
            moves = ob.legal_moves(position)
            if not moves:
                break
            position = ob.push(position, rng.choice(moves))
            plain = ob.Position(position.board, position.turn, 0, -1, position.halfmove_clock, 1)
            mini = mc.MiniPosition(mc.STANDARD_8X8, plain.board, plain.turn, plain.halfmove_clock)
            assert [m.uci() for m in ob.legal_moves(plain)] == [
                mc.uci(mc.STANDARD_8X8, m) for m in mc.legal_moves(mini)
            ], ob.to_fen(plain)
            checked += 1
    assert checked > 500


def test_features_are_antisymmetric() -> None:
    rng = random.Random(3)
    position = mc.start()
    for _ in range(40):
        moves = mc.legal_moves(position)
        if not moves:
            break
        position = mc.push(position, rng.choice(moves))
        assert np.allclose(
            np.array(mc.features(mc.flip(position))), -np.array(mc.features(position))
        )


@pytest.mark.parametrize(
    ("horizon", "overrides"),
    [
        (2, {}),
        (2, {"include_parameter_information": False}),
        (2, {"epistemic_weight": 8.0}),
        (3, {}),
        (4, {}),
        (4, {"include_parameter_information": False}),
        (4, {"epistemic_weight": 8.0}),
        # Only a second opponent turn can expose the effect of a static belief.
        (4, {"anticipate_beliefs": False}),
    ],
)
def test_generic_planner_reproduces_full_board_planner(
    horizon: int, overrides: dict[str, bool | float]
) -> None:
    params = replace(bind_full_board(load("full_board_m5")), horizon_plies=horizon, **overrides)
    if horizon > 2:
        params = replace(params, candidate_limit=4, beam_width=2, reply_beam=2)
    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
    position = ob.from_fen(fen)
    reference = Planner(params).evaluate(position, params.D_type)
    generic = GenericPlanner(StandardRules(), params).evaluate(position, params.D_type)
    assert reference
    for r, g in zip(reference, generic, strict=True):
        assert (r.move, r.G, r.probability) == (g.move, g.G, g.probability)
        assert (r.efe, r.evaluation, r.reply_entropy) == (g.efe, g.evaluation, g.reply_entropy)
        np.testing.assert_array_equal(r.outcome, g.outcome)


def test_minichess_agent_uses_replaced_planner_parameters() -> None:
    agent = MinichessAgent.from_model()
    game = mc.MiniGame()
    game.push(agent.select_move(game))
    reply = game.legal_moves()[0]
    learned = agent.observe(game.position, reply).copy()
    game.push(reply)
    assert not np.array_equal(learned, agent.params.D_type)

    agent.params = replace(
        agent.params, horizon_plies=3, include_parameter_information=False, epistemic_weight=8.0
    )
    assert agent.select_move(game) in game.legal_moves()
    assert len(agent.decisions) == 2
    np.testing.assert_array_equal(agent.decisions[-1].belief, learned)
    evaluations = agent.decisions[-1].evaluations
    # The ablation keeps reporting the information gain but excludes it from G.
    assert any(e.efe.epistemic > 0 for e in evaluations)
    assert all(e.efe.future == e.G and e.efe.epistemic_weight == 8.0 for e in evaluations)


def test_minichess_document_conforms() -> None:
    assert check(load("minichess_gardner_m1")) == []


def test_agent_plays_legal_games_and_mates_in_one() -> None:
    agent = MinichessAgent.from_model()
    record = play_mini_game(agent, RandomMiniAgent(4), max_plies=40)
    replay = mc.MiniGame()
    for text in record.moves:
        replay.push(mc.move_from_uci(mc.GARDNER, text))
    game = mc.MiniGame(positions=[mc.from_fen("k4/5/1K3/5/2Q2 w - - 0 1")])
    move = agent.select_move(game)
    after = mc.push(game.position, move)
    assert mc.position_outcome(after) == mc.MiniOutcome(mc.CHECKMATE, 0)


@pytest.mark.slow
def test_agent_beats_baselines() -> None:
    agent = MinichessAgent.from_model()
    for seed in range(3):
        assert play_mini_game(agent, RandomMiniAgent(seed)).result == "1-0"
        assert play_mini_game(GreedyMiniAgent(seed), agent).result == "0-1"
