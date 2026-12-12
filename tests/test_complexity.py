"""Complexity accounting behind experiment C1: exact sizes, counters, estimator, render."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

import gnn_chess.models as models_package
from gnn_chess.complexity import chess_stats as cs
from gnn_chess.complexity.accounting import account, gnn_estimates
from gnn_chess.complexity.exact_models import exact_sizes
from gnn_chess.complexity.planner_cost import (
    analytic_evaluations,
    count_evaluations,
    measure,
)
from gnn_chess.complexity.references import RAW_ENCODING_LOG10, REFERENCES
from gnn_chess.encode.features import evaluation_count, features
from gnn_chess.experiments.c1_complexity import EXPERIMENT
from gnn_chess.models import load, manifest
from gnn_chess.oracle.board import starting_position


def _model_file(name: str) -> Path:
    return Path(models_package.__file__).parent / manifest()["models"][name]["file"]


def test_analytic_planner_model() -> None:
    assert analytic_evaluations(20.0, 1, 4, 4) == 20.0
    assert analytic_evaluations(20.0, 2, 4, 4) == 400.0
    assert analytic_evaluations(20.0, 3, 2, 2) == 20.0 * (20.0 + 2.0 * (20.0 + 2.0))
    assert analytic_evaluations(20.0, 4, 4, 4) == 20.0 * (20.0 + 4.0 * (20.0 + 4.0 * 20.0))
    assert analytic_evaluations(3.0, 3, 4, 4) == 3.0 * (3.0 + 3.0 * (3.0 + 3.0))
    with pytest.raises(ValueError):
        analytic_evaluations(20.0, 5, 4, 4)


def test_counter_counts_one_evaluation_per_move_at_horizon_one() -> None:
    rows = measure([starting_position()], [(1, 4, 4)])
    assert rows[0]["per_position"] == [20] == [rows[0]["mean_root_branching"]]
    assert rows[0]["analytic_mean"] == 20.0
    with count_evaluations() as counter:
        features(starting_position())
    assert counter.calls == 1
    before = evaluation_count()
    with pytest.raises(RuntimeError), count_evaluations() as failed:
        features(starting_position())
        raise RuntimeError
    assert failed.calls == 1 == evaluation_count() - before


def test_record_position_has_218_moves_in_the_oracle() -> None:
    check = cs.max_moves_check()
    assert check["oracle"] == check["expected"] == 218
    if cs.python_chess_available():
        assert check["python_chess"] == 218


def test_full_board_accounting() -> None:
    exact = account(load("full_board_m5"), _model_file("full_board_m5"))
    assert exact["tier"] == "T-C"
    assert exact["hidden_state_log10"] == pytest.approx(75.87, abs=0.01)
    assert exact["hidden_state_log10"] > RAW_ENCODING_LOG10
    assert exact["dense_transition_log10_entries"] == pytest.approx(
        2 * exact["board_factor_log10"] + math.log10(218), abs=1e-3
    )
    assert exact["dense_transition_log10_entries"] == pytest.approx(151.92, abs=0.01)
    assert exact["largest_tensor"] == "A_m70"
    assert exact["largest_tensor_log10_entries"] == pytest.approx(77.0, abs=0.01)
    assert exact["inline_bytes"] == 8 * exact["inline_values"]
    assert set(exact["symbolic_dimensions"]) == {"num_board_states", "num_legal_moves"}


def test_inline_model_accounting_is_exact() -> None:
    exact = account(load("hexapawn_m0_white"), _model_file("hexapawn_m0_white"))
    assert exact["tier"] == "T-A"
    assert exact["dense_transition_log10_entries"] is None
    assert exact["sidecar_bytes"] == 0
    assert exact["symbolic_dimensions"] == []


def test_gnn_estimator_runs_on_a_small_model() -> None:
    estimate = gnn_estimates(_model_file("hexapawn_m0_white"))
    assert estimate["ok"] is True
    assert estimate["memory_kb"] > 0
    assert estimate["total_flops"] > 0


def test_random_games_summary_and_python_chess_agreement() -> None:
    samples = cs.random_games(2, seed=1, max_plies=40)
    ours = cs.summarise(samples)
    assert ours["games"] == 2
    assert sum(ours["histogram"]) == ours["positions"]
    assert ours["game_tree_log10"] == pytest.approx(
        ours["mean_game_plies"] * math.log10(ours["mean_branching"]), abs=0.15
    )
    if cs.python_chess_available():
        assert cs.summarise(samples, "reference_counts")["histogram"] == ours["histogram"]


def test_exact_sizes_quick() -> None:
    exact = exact_sizes(quick=True)
    assert exact["hexapawn"]["reachable_positions"] == 135
    assert exact["minichess"]["perft"] == [7, 53, 506, 4775]
    for stats in exact["endgames"].values():
        assert 0 < stats["canonical_positions"] < stats["raw_indices"] == 2 * 64**3


def test_references_carry_bibliography_keys() -> None:
    bib = (
        Path(__file__).resolve().parents[1] / "docs" / "manuscript" / "references.bib"
    ).read_text(encoding="utf-8")
    for _, value, key in REFERENCES:
        assert value > 40
        assert "{" + key + "," in bib


def test_c1_render_on_a_small_result() -> None:
    samples = cs.random_games(2, seed=1, max_plies=40)
    summary = cs.summarise(samples)
    name = "hexapawn_m0_white"
    result = {
        "models": {
            name: {
                "exact": account(load(name), _model_file(name)),
                "gnn_estimator": gnn_estimates(_model_file(name)),
            }
        },
        "chess": {
            "random_oracle": summary,
            "agent_self_play": summary,
            "max_moves": cs.max_moves_check(),
            "perft_growth": cs.perft_growth(),
            "oracles_agree": True,
        },
        "planner": measure([starting_position()], [(1, 4, 4)]),
        "exact": exact_sizes(quick=True),
        "references": [],
    }
    text = "\n".join(EXPERIMENT.render(result))
    assert f"`{name}`" in text
    assert "218-move record position: oracle 218" in text
    assert "Hexapawn 135 reachable positions" in text


def test_complexity_figures_are_registered_and_skip_without_results(tmp_path: Path) -> None:
    from gnn_chess.viz import fig_complexity
    from gnn_chess.viz.figures import discover

    registered = discover()
    for figure in fig_complexity.FIGURES:
        assert figure.name in registered
        assert figure.caption.endswith(".")
        assert figure.build({}, tmp_path) == []
