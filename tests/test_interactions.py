"""E16 depth x dimension interactions: players, the decision check, the analysis, figures."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gnn_chess.aif.planner import Planner
from gnn_chess.experiments import e16_interactions as e16
from gnn_chess.rating.openings import openings
from gnn_chess.rating.players import BY_NAME, _declared_variant
from gnn_chess.rating.tournament import COST_RANK, GameSpec, play
from gnn_chess.viz import fig_interactions, style


def _params(agent: object) -> Any:
    return agent.params  # type: ignore[attr-defined]


def test_every_cell_is_a_registered_player_at_its_depth() -> None:
    for f in e16.FACTORS:
        assert set(f.cells) == {(d, s) for d in f.depths for s in f.settings}
        assert f.declared in f.settings and set(f.anchors) <= set(BY_NAME)
        for (d, _), name in f.cells.items():
            assert BY_NAME[name].settings["horizon_plies"] == d
    for name in e16.new_players():
        spec = BY_NAME[name]
        assert name in COST_RANK and spec.group in style.GROUP_COLOURS
        assert spec.settings["beam_width"] == spec.settings["reply_beam"]


@pytest.mark.parametrize("name", ["gnn-h3-epi16", "gnn-h1-lam3", "gnn-h4-gam0"])
def test_registered_cells_change_only_their_setting(name: str) -> None:
    spec = BY_NAME[name]
    s = dict(spec.settings)
    h, b = s.pop("horizon_plies"), s.pop("beam_width")
    s.pop("reply_beam")
    (field, _), *_ = s.items()
    built, variant = _params(spec.build(0)), _params(_declared_variant(h, b, b, **s)(0))
    base = _params(_declared_variant(h, b, b)(0))
    assert (built.horizon_plies, built.beam_width, built.reply_beam) == (h, b, b)
    for attr in ("epistemic_weight", "gamma", "include_parameter_information"):
        assert getattr(built, attr) == getattr(variant, attr)
    assert np.array_equal(built.C_eval, variant.C_eval)
    changed = "C_eval" if field == "lambda_eval" else field
    assert not np.array_equal(getattr(built, changed), getattr(base, changed))


def test_noepi_is_the_zero_epistemic_weight_cell() -> None:
    """E12's ``gnn-noepi`` drops the term; E16 reads it as omega = 0 at horizon 2."""
    noepi = Planner(_params(BY_NAME["gnn-noepi"].build(0)))
    zero = Planner(_params(_declared_variant(2, 4, 4, epistemic_weight=0.0)(0)))
    for opening in openings()[:2]:
        prior = noepi.params.D_type
        a = [(e.move, e.G) for e in noepi.evaluate(opening.position, prior)]
        b = [(e.move, e.G) for e in zero.evaluate(opening.position, prior)]
        assert a == b


@pytest.fixture(scope="module")
def check_items() -> list[e16.Item]:
    """Positions of two short seeded games with ``gnn-h1`` to move (beliefs updated)."""
    records = [
        play(GameSpec(k, white, black, k, 100 + k, 16))
        for k, (white, black) in enumerate([("gnn-h1", "typed-tactician"), ("greedy", "gnn-h1")])
    ]
    return e16.check_positions(records)


def test_check_positions_follow_the_games(check_items: list[e16.Item]) -> None:
    # gnn-h1 moves 8 times in the first game (16 plies, adjudicated) and 7 in the
    # second, which it wins by mate after 14 plies (measured).
    assert len(check_items) == 15
    priors = [item[1] for item in check_items]
    assert np.allclose(priors[0], 0.25) and not np.allclose(priors[-1], 0.25)
    assert all(math.isclose(float(b.sum()), 1.0) for b in priors)


def test_horizon_one_cells_are_degenerate(check_items: list[e16.Item]) -> None:
    """At horizon 1 omega and gamma never enter G and lambda only rescales it monotonically.

    No opponent node lies inside a one-ply plan, so the information gain is
    zero; G is a strictly decreasing function of the leaf evaluation for every
    lambda >= 0 (draws sit at e = 0, where the symmetric outcome model gives the
    draw's own cost), so the order of moves is the order by evaluation, up to
    floating-point ties. In this sample two of Black's moves have evaluations
    10.168333333333335 and 10.168333333333333: lambda = 0 rounds their G equal
    and breaks the tie by UCI, lambda = 0.3 orders them by the last bit.
    """
    plan = [(f, 1, 4, True) for f in e16.FACTORS[:2]] + [
        (e16.BY_KEY["sophistication"], 1, 4, False)
    ]
    checks, provenance = e16.decision_checks(check_items, 15, 0, workers=1, plan=plan)
    status = {c["key"]: c["status"] for c in checks}
    assert status == {
        "epistemic-h1-0": "inert",
        "epistemic-h1-16": "inert",
        "pragmatic-h1-0": "order-preserving",
        "pragmatic-h1-3": "order-preserving",
        "sophistication-h1-0": "inert",
    }
    assert all(c["orders_reversed"] == 0 and c["positions"] == 15 for c in checks)
    assert all(c["decisions_changed"] == c["tie_breaks"] for c in checks)
    lam = [c for c in checks if c["factor"] == "pragmatic"]
    assert all(c["max_abs_delta_g"] > 0 for c in lam)  # G changes, the order does not
    assert e16.degenerate_cells(checks) == {
        ("epistemic", 1, 0.0),
        ("epistemic", 1, 16.0),
        ("pragmatic", 1, 0.0),
        ("pragmatic", 1, 3.0),
    }
    assert provenance["evaluations"] == 15 * 6


def test_the_check_detects_a_changed_decision() -> None:
    """Positive control: from opening 0 under the prior belief, omega = 16 picks h2h4
    at horizon 2 where the declared weight picks d2d4 (measured)."""
    from collections import Counter

    params = _params(BY_NAME["gnn-h2"].build(0))
    item = (openings()[0].position, params.D_type.copy(), Counter[Any]())
    plan = [(e16.BY_KEY["epistemic"], 2, 4, True)]
    checks, _ = e16.decision_checks([item], 1, 1, workers=1, plan=plan)
    by = {c["key"]: c for c in checks}
    assert by["epistemic-h2-16"]["status"] == "active"
    assert by["epistemic-h2-16"]["decisions_changed"] == 1
    assert by["epistemic-h2-16"]["tie_breaks"] == 0
    assert not by["epistemic-h2-0"]["degenerate"]
    assert e16.degenerate_cells(checks) == set()


def test_check_cache_is_reused_only_for_the_same_positions(
    check_items: list[e16.Item], tmp_path: Path
) -> None:
    plan = [(e16.BY_KEY["epistemic"], 1, 4, True)]
    cache = tmp_path / "checks.json"
    first, p1 = e16.decision_checks(check_items, 4, 0, 1, cache, plan)
    again, p2 = e16.decision_checks(check_items, 4, 0, 1, cache, plan)
    assert first == again and not p1["cached"] and p2["cached"]
    _, p3 = e16.decision_checks(check_items, 5, 0, 1, cache, plan)
    assert not p3["cached"]


@pytest.mark.parametrize("in_design", [True, False])
def test_check_cache_tracks_whether_a_check_is_in_the_design(
    check_items: list[e16.Item], tmp_path: Path, in_design: bool
) -> None:
    factor = e16.BY_KEY["epistemic"]
    cache = tmp_path / "checks.json"
    e16.decision_checks(check_items, 1, 0, 1, cache, [(factor, 1, 4, not in_design)])

    plan = [(factor, 1, 4, in_design)]
    checks, provenance = e16.decision_checks(check_items, 1, 0, 1, cache, plan)
    fresh_checks, _ = e16.decision_checks(check_items, 1, 0, 1, plan=plan)

    assert not provenance["cached"]
    assert checks
    assert checks == fresh_checks
    assert all(check["in_design"] == in_design for check in checks)
    expected = {("epistemic", 1, 0.0), ("epistemic", 1, 16.0)} if in_design else set()
    assert e16.degenerate_cells(checks) == expected


def test_pairings_skip_degenerate_cells_and_played_pairs() -> None:
    degenerate = {("epistemic", 1, 0.0), ("epistemic", 1, 16.0)}
    played = {frozenset(("gnn-h3-epi0", "gnn-h1"))}
    pairs = e16.pairings(degenerate, played)
    players = {a for a, _ in pairs}
    assert not players & {"gnn-h1-epi0", "gnn-h1-epi16"}
    assert {"gnn-h1-lam0", "gnn-h1-lam3", "gnn-h3-epi0", "gnn-h4-gam0"} <= players
    assert ("gnn-h3-epi0", "gnn-h1") not in pairs and ("gnn-h3-epi0", "gnn-h2") in pairs
    assert len({frozenset(p) for p in pairs}) == len(pairs)
    assert all(a != b for a, b in pairs)
    # gnn-h3 is both a cell (omega = 1, lambda = 0.3) and an anchor: it never meets itself
    # and each pairing appears once whichever factor listed it first.
    assert ("gnn-h3-lam3", "gnn-h3") in pairs and ("gnn-h3", "gnn-h3") not in pairs


def test_spread_and_chi_square_tail() -> None:
    assert e16.spread(5, 10) == [0, 1, 2, 3, 4]
    assert e16.spread(101, 3) == [0, 50, 100]
    for x, df, p in ((3.841459, 1, 0.05), (5.991465, 2, 0.05), (7.814728, 3, 0.05)):
        assert e16.chi2_sf(x, df) == pytest.approx(p, abs=1e-6)
    assert e16.chi2_sf(9.487729, 4) == pytest.approx(0.05, abs=1e-6)
    assert e16.chi2_sf(11.070498, 5) == pytest.approx(0.05, abs=1e-6)
    assert e16.chi2_sf(0.0, 3) == 1.0


# ------------------------------------------------------------ synthetic ratings

DEPTH = {1: 600.0, 2: 900.0, 3: 1000.0, 4: 980.0}
#: A known interaction: omega 16 is worth 0 at h1 (degenerate), 40 at h2 and 140 at h3.
OMEGA = {(2, 16.0): 40.0, (3, 16.0): 140.0}
#: Lambda is additive: 3 per pawn is worth 50 at h2 and h3 (0 at h1, degenerate).
LAMBDA = {(2, 3.0): 50.0, (3, 3.0): 50.0}
#: The gamma = 0 penalty is 100 at h3 and 100 at h4 (no interaction).
GAMMA = {(3, 0.0): -100.0, (4, 0.0): -100.0}
SD = 12.0


def _synthetic() -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any], set[Any]]:
    truth: dict[str, float] = {}
    for f, extra in zip(e16.FACTORS, (OMEGA, LAMBDA, GAMMA), strict=True):
        for (d, s), name in f.cells.items():
            truth[name] = DEPTH[d] + extra.get((d, s), 0.0)
    rng = np.random.default_rng(3)
    boot = {n: e + rng.normal(0.0, SD, size=2000) for n, e in sorted(truth.items())}
    point = {
        n: {"player": n, "elo": e, "low": e - 2 * SD, "high": e + 2 * SD, "games": 96}
        for n, e in truth.items()
    }
    compute = {n: {"evaluations_per_move": 100.0, "seconds_per_move": 0.1} for n in truth}
    degenerate = {("epistemic", 1, 0.0), ("epistemic", 1, 16.0)}
    degenerate |= {("pragmatic", 1, 0.0), ("pragmatic", 1, 3.0)}
    return point, boot, compute, degenerate


def test_analysis_recovers_a_known_interaction() -> None:
    point, boot, compute, degenerate = _synthetic()
    out = e16.analyse(point, boot, compute, degenerate)
    epi = out["factors"]["epistemic"]
    cells = {c["key"]: c for c in epi["cells"]}
    assert cells["h1-16"]["status"] == "degenerate" and cells["h1-16"]["rated_as"] == "gnn-h1"
    assert cells["h1-16"]["elo"] == point["gnn-h1"]["elo"]
    simple = {e["key"]: e for e in epi["simple_effects"]}
    assert simple["h1-16v0"]["structural_zero"] and simple["h1-16v0"]["p_positive"] is None
    assert simple["h1-16v0"]["interval"] == [0.0, 0.0]
    assert simple["h3-16v0"]["estimate"] == pytest.approx(140.0)
    did = {c["key"]: c for c in epi["interactions"]}
    assert set(did) == {"16v0-h2vh1", "16v0-h3vh2", "16v0-h3vh1"}
    assert did["16v0-h3vh2"]["estimate"] == pytest.approx(100.0)
    assert did["16v0-h3vh1"]["estimate"] == pytest.approx(140.0)
    assert did["16v0-h3vh2"]["interval"][0] > 0 and did["16v0-h3vh2"]["p_positive"] > 0.99
    assert "larger at h3 than at h2" in did["16v0-h3vh2"]["reading"]
    fit = epi["additive"]
    # The additive fit leaves +53 (h3, omega 16) and -40 (h1, omega 16) unexplained.
    assert cells["h3-16"]["residual"] == pytest.approx(53.3, abs=2)
    assert cells["h3-16"]["residual_reading"] == "above the additive prediction"
    assert cells["h1-16"]["residual_reading"] == "below the additive prediction"
    assert fit["depth_effects"][0]["reading"] == "below the grand mean"
    assert fit["p_value"] < 0.001 and fit["reading"].startswith("interaction detected")
    assert 0.0 < fit["interaction_share"] < 1.0
    lo, hi = fit["interaction_share_interval"]
    assert lo <= fit["interaction_share"] <= hi + 0.05
    assert fit["noise_interaction_share"] < fit["interaction_share"]
    shares = fit["depth_share"] + fit["setting_share"] + fit["interaction_share"]
    assert shares == pytest.approx(1.0, abs=0.002)
    # Residuals of the additive fit sum to zero along every row and column.
    table = np.array(
        [[cells[e16.cell_key(d, s)]["residual"] for s in (0.0, 1.0, 16.0)] for d in (1, 2, 3)]
    )
    assert np.allclose(table.sum(axis=0), 0, atol=0.2) and np.allclose(
        table.sum(axis=1), 0, atol=0.2
    )
    gains = {g["key"]: g for g in epi["depth_gains"]}
    assert set(gains) == {f"{s:g}-h{b}vh{a}" for s in (0, 1, 16) for a, b in ((1, 2), (2, 3))}
    assert gains["16-h3vh2"]["estimate"] == pytest.approx(200.0)


def test_analysis_reads_additive_factors_as_no_interaction() -> None:
    point, boot, compute, degenerate = _synthetic()
    out = e16.analyse(point, boot, compute, degenerate)
    soph = out["factors"]["sophistication"]
    assert [c["key"] for c in soph["interactions"]] == ["16v0-h4vh3"]
    did = soph["interactions"][0]
    assert did["estimate"] == pytest.approx(0.0)
    assert did["reading"] == "consistent with no interaction (interval includes zero)"
    assert soph["additive"]["df"] == 1
    penalty = out["gamma_penalty"]
    assert set(penalty) == {"h3", "h4", "h4_minus_h3"}
    assert penalty["h3"]["estimate"] == pytest.approx(100.0)
    assert "stronger" in penalty["h4"]["reading"]
    prag = out["factors"]["pragmatic"]
    did = {c["key"]: c for c in prag["interactions"]}
    assert did["3v0-h3vh2"]["estimate"] == pytest.approx(0.0)
    assert len(prag["simple_effects"]) == 6 and len(did) == 6
    assert prag["additive"]["df"] == 4


def test_missing_cells_are_reported_not_invented() -> None:
    point, boot, compute, degenerate = _synthetic()
    for name in ("gnn-h3-epi0", "gnn-h4-gam0"):
        del point[name], boot[name]
    out = e16.analyse(point, boot, compute, degenerate)
    epi = out["factors"]["epistemic"]
    cells = {c["key"]: c for c in epi["cells"]}
    assert cells["h3-0"]["status"] == "not played" and "elo" not in cells["h3-0"]
    assert epi["additive"] is None
    assert {c["key"] for c in epi["interactions"]} == {"16v0-h2vh1"}
    assert set(out["gamma_penalty"]) == {"h3"}


def _receipt() -> dict[str, Any]:
    point, boot, compute, degenerate = _synthetic()
    result = e16.analyse(point, boot, compute, degenerate)
    return {"experiments": {"E16": {"result": result}}}


def test_render_reads_every_analysis() -> None:
    point, boot, compute, degenerate = _synthetic()
    result = {
        "protocol": {"games": 0, "pairings": 0, "joint_games": 0, "bootstrap_samples": 2000},
        "adjudicated_games": 0,
        "check": {"source": "synthetic", "positions": 1, "deep_positions": 1},
        "decision_checks": [],
        **e16.analyse(point, boot, compute, degenerate),
    }
    text = "\n".join(e16.render(result))
    for needle in ("Interaction contrasts", "Additive fit", "(= gnn-h1)", "Cost of γ = 0"):
        assert needle in text


@pytest.mark.parametrize("name", [f.name for f in fig_interactions.FIGURES])
def test_interaction_figures_build_deterministically(name: str, tmp_path: Path) -> None:
    figure = next(f for f in fig_interactions.FIGURES if f.name == name)
    assert figure.caption.endswith("(E16).")
    assert figure.build({}, tmp_path) == []
    digests = []
    for run in ("a", "b"):
        out = tmp_path / run
        out.mkdir()
        files = figure.build(_receipt(), out)
        assert [f.name for f in files] == [f"{name}.png"]
        digests.append(hashlib.sha256(files[0].read_bytes()).hexdigest())
    assert digests[0] == digests[1]


@pytest.mark.slow
def test_quick_mode_runs_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """E12, E14 and E16 in quick mode against a scratch output tree (about a minute)."""
    from gnn_chess.experiments import e12_tournament, e14_dimensions

    for module in (e12_tournament, e14_dimensions, e16):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    e12_tournament.run(True)
    e14_dimensions.run(True)
    result = e16.run(True)
    assert result["protocol"]["games"] == 4 and result["protocol"]["pairings"] == 2
    assert result["protocol"]["new_players"] == ["gnn-h3-epi16", "gnn-h4-gam0"]
    assert {"epistemic-h1-0", "pragmatic-h1-3"} <= set(result["degenerate_cells"])
    assert (tmp_path / result["check_file"]).is_file()
    again = e16.run(True)  # re-analysis: games and checks are loaded, not replayed
    assert again["check"]["cached"] and again["resumed_games"] == 4
    assert again["joint_ratings"] == result["joint_ratings"]
