"""E17: shrunk opponent types, matched variants, per-game probes and the analysis."""

from __future__ import annotations

import itertools
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gnn_chess.experiments import e17_distinguishability as e17
from gnn_chess.gnn.binding import bind_full_board
from gnn_chess.models import load
from gnn_chess.oracle.game import Game
from gnn_chess.rating.openings import openings
from gnn_chess.rating.players import (
    BY_NAME,
    PROBING_WEIGHTS,
    TYPE_SHRINKAGES,
    _declared_variant,
    probing_agent,
    probing_opponent,
)
from gnn_chess.rating.tournament import GameSpec, play, run


def _declared() -> Any:
    return bind_full_board(load("full_board_m5"))


def test_zero_shrinkage_is_the_declared_model() -> None:
    declared = _declared()
    assert declared.types.shrunk(0.0) is declared.types
    variant = BY_NAME[probing_agent(0.0, 1.0)].build(0).params  # type: ignore[attr-defined]
    for f in fields(declared):
        a, b = getattr(declared, f.name), getattr(variant, f.name)
        if isinstance(a, np.ndarray):
            assert np.array_equal(a, b), f.name
        elif f.name == "types":
            assert a.names == b.names
            assert np.array_equal(a.beta, b.beta) and np.array_equal(a.weights, b.weights)
        else:
            assert a == b, f.name
    opponent = BY_NAME[probing_opponent("tactician", 0.0)].build(5).types  # type: ignore[attr-defined]
    assert np.array_equal(opponent.weights, declared.types.weights)
    assert np.array_equal(opponent.beta, declared.types.beta)


def test_zero_shrinkage_reproduces_declared_play() -> None:
    games = [Game.from_position(o.position) for o in openings()[:2]]
    plain = [BY_NAME["gnn-h2"].build(0).select_move(g) for g in games]
    matched = [BY_NAME[probing_agent(0.0, 1.0)].build(0).select_move(g) for g in games]
    assert plain == matched
    for name in ("materialist", "positional", "tactician"):
        declared = BY_NAME[f"typed-{name}"].build(11)
        shrunk = BY_NAME[probing_opponent(name, 0.0)].build(11)
        assert [declared.select_move(g) for g in games] == [shrunk.select_move(g) for g in games]


def test_shrinkage_pulls_typed_weights_to_their_mean() -> None:
    types = _declared().types
    typed = types.beta > 0
    mean = types.weights[typed].mean(axis=0)
    for s in (0.5, 0.95, 1.0):
        shrunk = types.shrunk(s)
        assert np.array_equal(shrunk.beta, types.beta)
        assert np.array_equal(shrunk.weights[~typed], types.weights[~typed])
        assert np.allclose(shrunk.weights[typed] - mean, (1 - s) * (types.weights[typed] - mean))
    assert np.allclose(types.shrunk(1.0).weights[typed], mean)
    with pytest.raises(ValueError):
        types.shrunk(1.5)


def test_variants_are_matched_to_their_opponents() -> None:
    for s in TYPE_SHRINKAGES:
        agent = BY_NAME[probing_agent(s, 16.0)].build(0)
        opponent = BY_NAME[probing_opponent("positional", s)].build(0)
        assert agent.params.epistemic_weight == 16.0  # type: ignore[attr-defined]
        assert np.array_equal(
            agent.params.types.weights,  # type: ignore[attr-defined]
            opponent.types.weights,  # type: ignore[attr-defined]
        )
    lam = _declared_variant(2, 4, 4, type_shrinkage=0.8)(0).params  # type: ignore[attr-defined]
    assert np.allclose(lam.types.weights, _declared().types.shrunk(0.8).weights)


def test_divergence_falls_with_shrinkage() -> None:
    positions = e17.reference_positions(1, every=12)  # two positions, both from the Italian
    rows = e17.distinguishability((0.0, 0.5, 0.8, 0.95, 1.0), positions)
    for key in ("js_typed", "information_typed", "headroom_typed", "js_all"):
        values = [r[key] for r in rows]
        assert all(a > b for a, b in itertools.pairwise(values)), key
    assert rows[-1]["js_typed"] == pytest.approx(0.0, abs=1e-9)
    assert rows[-1]["information_typed"] == pytest.approx(0.0, abs=1e-9)
    # The uniform hypothesis stays distinct from the others at every s.
    assert rows[-1]["js_all"] > 0.05


def test_identification_is_scored_over_a_fixed_window() -> None:
    assert e17.identification([True, True], window=5) == 1
    assert e17.identification([False, True, False, True], window=5) == 4
    assert e17.identification([True, False], window=5) == 6
    assert e17.identification([], window=5) == 6


def test_game_indices_are_unique_and_subset_stable() -> None:
    full = e17.schedule(TYPE_SHRINKAGES, PROBING_WEIGHTS, e17.TRUE_TYPES, range(8), 2, 80)
    assert len({g.index for g in full}) == len(full) == 4 * 4 * 3 * 8 * 2 * 2
    part = e17.schedule((0.8,), (0.0, 16.0), ("tactician",), [3], 1, 80)
    by_index = {g.index: g for g in full}
    assert all(by_index[g.index] == g for g in part)
    # The omega arms of a unit share the seed (paired games).
    seeds = {(g.opening, g.seed) for g in part}
    assert len(seeds) == 2


def _row(s: float, w: float, unit: tuple[Any, ...], effect: float, noise: float) -> dict[str, Any]:
    ident = 10.0 - effect * w / 16 + noise
    post = min(1.0, 0.5 + 0.02 * effect * w / 16 + noise / 50)
    return {
        "unit": unit,
        "shrinkage": s,
        "weight": w,
        "truth": unit[0],
        "moves": ("a",) if w == 0 else ("b",),
        "curve": [post] * (e17.WINDOW + 1),
        "identification": ident,
        "identified": 1.0,
        "mode_correct_10": 1.0,
        "log_posterior_10": float(np.log(post)),
        "posterior_5": post,
        "posterior_10": post,
        "score": 1.0,
        "plies": 40.0,
        "adjudicated": 0.0,
        "decisions": 20.0,
        "changed": 2.0 * w / 16,
        "cost": 0.1 * w / 16,
        "information": 0.05 * w / 16,
        "opponent_moves": 20.0,
        "changed_plies": [4, 40] if w else [],
        "late_decisions": 5.0,
    }


def test_analysis_recovers_a_planted_trend() -> None:
    """Benefit planted as 4 opponent moves x s: positive slope, clear at high s."""
    rng = np.random.default_rng(3)
    rows = []
    for s in (0.0, 0.5, 0.8, 0.95):
        for truth in ("materialist", "tactician"):
            for k in range(12):
                unit = (truth, k % 8, "white" if k % 2 else "black", k)
                noise = float(rng.normal(0, 1))
                rows += [_row(s, w, unit, 4.0 * s, noise) for w in (0.0, 4.0, 16.0)]
    out = e17.analyse(rows, samples=300)
    assert out["incomplete_units"] == 0
    assert len(out["cells"]) == 12 and all(c["games"] == 24 for c in out["cells"])
    ident = {b["contrast"]: b for b in out["benefits"]["identification"]}
    assert ident["s0_w16"]["benefit"] == pytest.approx(0.0, abs=1e-9)
    assert ident["s0.95_w16"]["benefit"] == pytest.approx(3.8)
    assert ident["s0.95_w16"]["low"] > 0 and ident["s0.95_w16"]["p_positive"] == 1.0
    assert ident["s0.95_w4"]["benefit"] == pytest.approx(0.95)
    for b in ident.values():
        assert b["low"] <= b["benefit"] <= b["high"]
        assert b["identical_to_omega0"] == 0.0
    slope = {t["contrast"]: t for t in out["trend"]["identification"]}["w16"]
    assert slope["slope"] == pytest.approx(4.0) and slope["low"] > 0
    assert "clearly grows" in slope["reading"]
    score = out["benefits"]["score"][0]
    assert score["benefit"] == 0 and score["low"] == score["high"] == 0
    assert "single value zero" in score["reading"]
    zero = next(c for c in out["cells"] if c["cell"] == "s0.5_w0")
    assert zero["changed_fraction"] == 0.0 and zero["identical_to_omega0"] == 1.0
    assert zero["changed_median_ply"] is None and zero["decisions_late_fraction"] == 0.25
    heavy = next(c for c in out["cells"] if c["cell"] == "s0.5_w16")
    assert heavy["changed_late_fraction"] == 0.5 and heavy["changed_median_ply"] == 22.0
    assert out["translation"]["correlation"] is None  # the score never varies


def test_play_game_replaces_the_default_player() -> None:
    specs = [GameSpec(0, "random", "greedy", 0, seed=3, ply_cap=4)]

    records = run(specs, workers=1, play_game=_tagged)
    assert records[0]["tag"] == "custom" and records[0]["plies"] == 4


def _tagged(spec: GameSpec) -> dict[str, Any]:
    return {**play(spec), "tag": "custom"}


def test_probe_records_posteriors_and_changed_choices() -> None:
    """Two short paired games at s = 0: omega = 16 departs from omega = 0's choices."""
    records = {}
    for w in (0.0, 16.0):
        spec = GameSpec(0, probing_agent(0.0, w), probing_opponent("tactician", 0.0), 0, 7, 6)
        records[w] = e17.play_probe(spec)
    for w, record in records.items():
        p = record["probe"]
        assert p["agent"] == "white" and p["truth"] == "tactician" and p["weight"] == w
        assert p["decisions"] == 3 and len(p["log_truth"]) == len(p["posteriors"]) == 3
        assert all(abs(sum(q) - 1) < 1e-4 for q in p["posteriors"])
        row = e17.game_metrics(record)
        assert row["late_decisions"] == 0.0  # a 6-ply game has no decision from ply 30
        assert row["curve"][0] == pytest.approx(0.25, abs=1e-5)  # logs kept to 5 decimals
        assert row["posterior_5"] == pytest.approx(np.exp(p["log_truth"][-1]))
    assert records[0.0]["probe"]["changed"] == 0
    # Measured: omega = 16 opens h2-h4 where omega = 0 plays d2-d4 (Italian, seed 7),
    # paying 0.86 nats of expected cost.
    assert records[16.0]["probe"]["changed"] >= 1
    assert records[16.0]["probe"]["cost_paid_nats"] > 0


def test_checkpoint_and_play_log_use_the_same_game_specification(tmp_path: Path) -> None:
    spec = GameSpec(0, probing_agent(0.0, 0.0), probing_opponent("tactician", 0.0), 0, 7, 2)
    games_path = tmp_path / "games.jsonl"
    checkpoint = games_path.with_suffix(".partial.jsonl")
    completed = run([spec], workers=1, checkpoint=checkpoint, play_game=e17.play_probe)

    resumed, _, played, log = e17._play_games([spec], games_path)
    assert resumed == completed and played == 0 and log == []
    assert not checkpoint.exists()

    longer = replace(spec, ply_cap=4)
    updated, _, played, log = e17._play_games([longer], games_path)
    assert updated[0]["plies"] == longer.ply_cap
    assert played == 1
    assert [entry["games_played"] for entry in log] == [1]

    reanalysed, _, played, repeated_log = e17._play_games([longer], games_path)
    assert reanalysed == updated and played == 0 and repeated_log == log


def test_play_log_keeps_only_invocations_that_played(tmp_path: Path) -> None:
    path = e17.runs_path(tmp_path / "games.jsonl")
    assert path.name == "games.runs.json"
    assert e17.record_play_run(path, 0, 1.0) == [] and not path.exists()
    first = e17.record_play_run(path, 12, 30.04)
    assert [r["games_played"] for r in first] == [12] and first[0]["wall_seconds"] == 30.0
    again = e17.record_play_run(path, 0, 2.0)  # a re-analysis adds nothing
    assert again == first
    assert len(e17.record_play_run(path, 3, 5.0)) == 2


def test_figures_build_from_a_synthetic_receipt(tmp_path: Path) -> None:
    from gnn_chess.viz.figures import discover

    rng = np.random.default_rng(5)
    rows = []
    for s in TYPE_SHRINKAGES:
        for k in range(8):
            unit = ("tactician", k, "white", k)
            noise = float(rng.normal(0, 1))
            rows += [_row(s, w, unit, 2.0, noise) for w in PROBING_WEIGHTS]
    receipt = {
        "protocol": {"shrinkages": list(TYPE_SHRINKAGES), "weights": list(PROBING_WEIGHTS)},
        "distinguishability": [
            {
                "shrinkage": s,
                "js_typed": 0.2 * (1 - s) ** 2,
                "information_typed": 0.25 * (1 - s) ** 2,
                "headroom_typed": 0.3 * (1 - s) ** 1.5,
            }
            for s in TYPE_SHRINKAGES
        ],
        **e17.analyse(rows, samples=50),
    }
    results = {"experiments": {"E17": {"result": receipt}}}
    figures = discover()
    for name in ("probing_distinguishability", "probing_cost"):
        digests = []
        for run_name in ("a", "b"):
            out = tmp_path / f"{name}-{run_name}"
            out.mkdir()
            files = figures[name].build(results, out)
            assert len(files) == 1 and files[0].stat().st_size > 10_000
            digests.append(files[0].read_bytes())
        assert digests[0] == digests[1]
        assert figures[name].build({}, tmp_path) == []  # nothing recorded, nothing drawn
