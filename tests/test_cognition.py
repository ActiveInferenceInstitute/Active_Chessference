"""Cognition families: M7 metareasoning, M8 hierarchy, M11 theory of mind, E6 ablation."""

from __future__ import annotations

import numpy as np
import pytest

from gnn_chess.aif.agent import GNNChessAgent
from gnn_chess.aif.efe import EFEComponents
from gnn_chess.aif.hierarchy import (
    danger_bin,
    game_phase,
    king_danger,
    material_bin,
    phase_bin,
)
from gnn_chess.aif.theory_of_mind import MirrorOpponentTypes
from gnn_chess.encode.features import features
from gnn_chess.generate import cognition as gen
from gnn_chess.gnn.cognition import (
    bind_m7,
    bind_m8,
    bind_m11,
    conformance_m7,
    conformance_m8,
    conformance_m11,
    hierarchical_agent,
    meta_agent,
    tom_agent,
)
from gnn_chess.models import load
from gnn_chess.oracle import Game, from_fen, legal_moves, starting_position
from gnn_chess.oracle.board import BLACK, WHITE, push


def test_cognition_documents_conform() -> None:
    assert conformance_m7(load("eval_uncertainty_m7")) == []
    assert conformance_m8(load("hierarchical_m8")) == []
    assert conformance_m11(load("multiagent_m11")) == []


def test_m7_tensors_come_from_the_calibration_file() -> None:
    calibration = gen.load_calibration()
    tensors = gen.m7_tensors(calibration)
    meta = bind_m7(load("eval_uncertainty_m7"))
    assert np.array_equal(meta.A_gap, tensors["A_m0"])
    assert np.array_equal(meta.A_deep, tensors["A_m1"])
    assert len(calibration["records"]) == calibration["settings"]["positions"]
    assert gen.rank_bin(1) == 0 and gen.rank_bin(9) == 3


def test_m7_decision_terms_are_consistent() -> None:
    meta = bind_m7(load("eval_uncertainty_m7"))
    for gap in (0.0, float(meta.gap_thresholds[-1]) + 10.0):
        query, q, terms = meta.decide(gap)
        assert np.isclose(q.sum(), 1.0)
        for name in ("none", "deep"):
            t = terms[name]
            assert 0.0 <= t["p_right"] <= 1.0
            assert t["G"] == pytest.approx(t["expected_cost"] - t["epistemic"])
        assert terms["none"]["epistemic"] == 0.0 and terms["deep"]["epistemic"] >= 0.0
        assert query == (terms["deep"]["G"] < terms["none"]["G"])


def test_meta_agent_policies_return_legal_moves() -> None:
    game = Game.from_position(from_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"))
    never = meta_agent("never")
    move = never.select_move(game)
    assert move in legal_moves(game.position) and not never.log[-1].queried
    with pytest.raises(ValueError):
        meta_agent("sometimes")


def test_level2_observations() -> None:
    start = starting_position()
    assert game_phase(start) == 1.0
    assert phase_bin(start, gen.PHASE_ENDGAME_BELOW, gen.PHASE_OPENING_FULLMOVES) == 0
    assert material_bin(start, WHITE, gen.MATERIAL_MARGIN) == 1
    assert king_danger(start, WHITE, gen.PHASE_ENDGAME_BELOW) == 0
    endgame = from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 60")
    assert phase_bin(endgame, gen.PHASE_ENDGAME_BELOW, gen.PHASE_OPENING_FULLMOVES) == 2
    assert material_bin(endgame, WHITE, gen.MATERIAL_MARGIN) == 2
    assert material_bin(endgame, BLACK, gen.MATERIAL_MARGIN) == 0
    exposed = from_fen("4k3/8/8/8/8/8/3q4/4K3 w - - 0 30")
    assert danger_bin(exposed, WHITE, gen.DANGER_EDGES, gen.PHASE_ENDGAME_BELOW) == 2


def test_plan_policy_depends_on_the_situation() -> None:
    model = bind_m8(load("hierarchical_m8"))
    chosen = []
    for i in range(len(model.situations)):
        q = np.full(len(model.situations), 0.02)
        q[i] = 1.0 - 0.02 * (len(q) - 1)
        chosen.append(model.plans[model.select(q, model.D_plan)[0]])
    assert chosen == ["attack", "consolidate", "convert", "defend"]
    assert np.allclose(model.B_plan.sum(axis=0), 1.0)


def test_hierarchical_agent_modulates_level1_weights() -> None:
    agent = hierarchical_agent()
    game = Game()
    move = agent.select_move(game)
    assert move in legal_moves(game.position)
    record = agent.plan_log[-1]
    expected = record.plan_belief @ agent.model.W_plan
    assert np.allclose(agent.inner.params.W_eval, expected)


def test_mirror_likelihood_prefers_the_movers_best_reply() -> None:
    params = bind_m11(load("multiagent_m11"))
    types = params.types
    assert isinstance(types, MirrorOpponentTypes)
    mirror = types.names.index("mirror")
    # Black to move can capture a hanging white queen.
    position = from_fen("4k3/8/8/3Q4/8/8/8/3r1K2 b - - 0 1")
    replies = legal_moves(position)
    feats = np.stack([features(push(position, r)) for r in replies])
    lik = types.likelihood(feats, position.turn)
    assert np.allclose(lik.sum(axis=1), 1.0)
    best = replies[int(np.argmax(lik[mirror]))]
    assert best.uci() == "d1d5"


def test_tom_agent_plays_legally() -> None:
    agent = tom_agent()
    game = Game()
    move = agent.select_move(game)
    assert move in legal_moves(game.position)
    assert agent.type_names[-1] == "mirror"


def test_parameter_information_ablation_excludes_epistemic_from_g() -> None:
    from gnn_chess.experiments.e06_probing import ablated_spec

    ablated = GNNChessAgent.from_spec(ablated_spec())
    assert ablated.params.include_parameter_information is False
    evaluations = ablated.evaluate(Game())
    for e in evaluations:
        assert pytest.approx(e.efe.expected_cost + e.efe.future) == e.G
    full = EFEComponents(1.0, 0.5)
    pragmatic_only = EFEComponents(1.0, 0.5, include_parameter_information=False)
    assert full.total == 0.5 and pragmatic_only.total == 1.0


@pytest.mark.slow
@pytest.mark.parametrize("key", ["E4", "E6", "E7", "E11"])
def test_cognition_experiments_quick(key: str) -> None:
    from gnn_chess.experiments import discover

    experiment = discover()[key]
    result = experiment.run(True)
    lines = experiment.render(result)
    assert lines and all(isinstance(line, str) for line in lines)
