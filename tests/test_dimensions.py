"""E14 model dimensions: declared variants, new planner settings and the analysis."""

from __future__ import annotations

import numpy as np
import pytest

from gnn_chess.aif import planner as planner_module
from gnn_chess.aif.efe import EFEComponents
from gnn_chess.aif.planner import Planner
from gnn_chess.experiments import e14_dimensions as e14
from gnn_chess.gnn.binding import bind_full_board
from gnn_chess.models import load
from gnn_chess.oracle.game import Game
from gnn_chess.rating.openings import openings
from gnn_chess.rating.players import BY_NAME, _declared_variant, _gnn
from gnn_chess.rating.tournament import COST_RANK


def test_every_dimension_player_is_registered_with_its_settings() -> None:
    for name in e14.new_players():
        spec = BY_NAME[name]
        assert spec.group in e14.ANCHORS_BY_GROUP
        assert spec.settings and spec.horizon is not None
        assert name in COST_RANK
    for name, horizon, _ in e14.GRID:
        assert BY_NAME[name].horizon == horizon
    for sweep in e14.SWEEPS.values():
        names = [n for n, _ in sweep["points"]]
        assert sweep["reference"] in names
        assert all(n in BY_NAME for n in names)
    anchors = {a for group in e14.ANCHORS_BY_GROUP.values() for a in group}
    assert anchors <= set(BY_NAME)


def _params(agent: object) -> object:
    return agent.params  # type: ignore[attr-defined]


def test_declared_variant_without_overrides_is_the_declared_agent() -> None:
    plain = _params(_gnn(2)(0))
    variant = _params(_declared_variant(2, 4, 4)(0))
    for field in ("C_out", "C_eval", "eval_bins", "W_eval", "A_sq", "D_type"):
        assert np.array_equal(getattr(plain, field), getattr(variant, field))
    for field in ("gamma", "horizon_plies", "beam_width", "reply_beam", "epistemic_weight"):
        assert getattr(plain, field) == getattr(variant, field)


def test_lambda_rederivation_matches_the_declared_preference() -> None:
    declared = bind_full_board(load("full_board_m5"))
    again = _params(_declared_variant(2, 4, 4, lambda_eval=0.3)(0))
    assert np.array_equal(declared.C_eval, again.C_eval)  # type: ignore[attr-defined]
    flat = _params(_declared_variant(2, 4, 4, lambda_eval=0.0)(0))
    assert not np.any(flat.C_eval)  # type: ignore[attr-defined]


def test_epistemic_weight_scales_only_the_information_term() -> None:
    base = EFEComponents(expected_cost=2.0, epistemic=0.25, future=0.5)
    heavy = EFEComponents(expected_cost=2.0, epistemic=0.25, future=0.5, epistemic_weight=8.0)
    assert base.total == pytest.approx(2.25)
    assert heavy.total == pytest.approx(0.5)
    off = EFEComponents(
        expected_cost=2.0, epistemic=0.25, include_parameter_information=False, epistemic_weight=8.0
    )
    assert off.total == pytest.approx(2.0)


def test_unit_epistemic_weight_leaves_choices_unchanged() -> None:
    games = [Game.from_position(o.position) for o in openings()[:2]]
    plain = [BY_NAME["gnn-h2"].build(0).select_move(g) for g in games]
    unit = [_declared_variant(2, 4, 4, epistemic_weight=1.0)(0).select_move(g) for g in games]
    assert plain == unit


def test_static_beliefs_skip_the_planned_bayes_update(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}
    original = planner_module.bayes_update

    def counting(*args: object, **kwargs: object) -> object:
        calls["n"] += 1
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(planner_module, "bayes_update", counting)
    declared = bind_full_board(load("full_board_m5"))
    position = openings()[0].position
    from dataclasses import replace

    for anticipate, expect_calls in ((True, True), (False, False)):
        calls["n"] = 0
        params = replace(
            declared, horizon_plies=3, beam_width=1, reply_beam=1, anticipate_beliefs=anticipate
        )
        Planner(params).evaluate(position, declared.D_type)
        assert (calls["n"] > 0) is expect_calls


def test_frontier_keeps_only_undominated_points() -> None:
    points = {"a": (10.0, 100.0), "b": (20.0, 90.0), "c": (30.0, 150.0), "d": (30.0, 140.0)}
    assert e14.frontier(points) == ["a", "c"]


def test_quadratic_recovers_a_known_curve() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = 10 + 50 * x - 4 * x**2
    assert np.allclose(e14.quadratic(x, y, np.ones_like(x)), [10, 50, -4])


def test_analysis_on_synthetic_ratings() -> None:
    names = {n for s in e14.SWEEPS.values() for n, _ in s["points"]} | {n for n, _, _ in e14.GRID}
    names |= set(e14.SHALLOW)
    rng = np.random.default_rng(0)
    elo = {n: float(k * 40) for k, n in enumerate(sorted(names))}
    point = {n: {"elo": e, "low": e - 50, "high": e + 50, "games": 48} for n, e in elo.items()}
    boot = {n: e + rng.normal(0, 25, size=200) for n, e in elo.items()}
    compute = {
        n: {"evaluations_per_move": 30.0 * (k + 1), "seconds_per_move": 0.01 * (k + 1)}
        for k, n in enumerate(sorted(names))
    }
    out = e14._analyse(point, boot, compute)
    assert set(out["sweeps"]) == set(e14.SWEEPS)
    assert len(out["depth_at_fixed_width"]) == 3 and len(out["width_at_fixed_depth"]) == 5
    for sweep in out["sweeps"].values():
        ref = [p for p in sweep["points"] if p["player"] == sweep["reference"]]
        assert len(ref) == 1 and ref[0]["vs_reference"] is None
        assert len(sweep["steps"]) == len(sweep["points"]) - 1
        assert sweep["range_interval"][0] <= sweep["range"] + 1e-9 or sweep["range"] >= 0
    assert [d["range"] for d in out["sensitivity"]] == sorted(
        (d["range"] for d in out["sensitivity"]), reverse=True
    )
    assert out["frontier"] and set(out["frontier"]) <= set(out["pooled"]["players"])
    costs = [f["evaluations_per_move"] for f in out["global_frontier"]]
    elos = [f["elo"] for f in out["global_frontier"]]
    assert costs == sorted(costs) and elos == sorted(elos)  # a frontier rises with cost
