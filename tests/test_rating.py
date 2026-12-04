"""Ratings, tournaments and compute measurement (E12/E13 machinery)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gnn_chess.oracle import from_fen
from gnn_chess.oracle.game import Game
from gnn_chess.rating import elo
from gnn_chess.rating.compute import measure
from gnn_chess.rating.openings import OPENING_LINES, openings
from gnn_chess.rating.players import BY_NAME, DEPTH_FAMILY, PLAYERS
from gnn_chess.rating.scaling import fit_scaling, marginal_steps
from gnn_chess.rating.tournament import (
    ADJUDICATION_MARGIN,
    GameSpec,
    material_lead,
    pairings,
    play,
    run,
    schedule,
)

TRUE_ELO = {"a": 0.0, "b": 200.0, "c": 400.0, "d": 600.0}


def _synthetic(games_per_pair: int, seed: int) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    names = list(TRUE_ELO)
    records: list[dict[str, object]] = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            p = 1.0 / (1.0 + 10 ** ((TRUE_ELO[b] - TRUE_ELO[a]) / 400))
            for k in range(games_per_pair):
                white, black, pw = (a, b, p) if k % 2 == 0 else (b, a, 1 - p)
                records.append(
                    {"white": white, "black": black, "white_score": float(rng.random() < pw)}
                )
    return records


def test_mle_recovers_known_strengths() -> None:
    records = _synthetic(400, seed=1)
    ratings = elo.fit(records, list(TRUE_ELO), anchor="a", prior_draws=0.0).as_dict()
    assert ratings["a"] == 0.0
    for name, truth in TRUE_ELO.items():
        assert abs(ratings[name] - truth) < 40, (name, ratings[name])


def test_bootstrap_intervals_cover_truth_and_are_deterministic() -> None:
    records = _synthetic(120, seed=2)
    summary = elo.summarise(
        records, list(TRUE_ELO), anchor="a", samples=200, seed=3, prior_draws=0.0
    )
    for row in summary["ratings"]:
        assert row["low"] - 1e-9 <= TRUE_ELO[row["player"]] <= row["high"] + 1e-9
    again = elo.bootstrap(records, list(TRUE_ELO), anchor="a", samples=20, seed=7)
    assert np.array_equal(
        again, elo.bootstrap(records, list(TRUE_ELO), anchor="a", samples=20, seed=7)
    )


def test_prior_draws_keep_a_perfect_record_finite() -> None:
    records = [{"white": "a", "black": "b", "white_score": 1.0} for _ in range(10)]
    ratings = elo.fit(records, ["a", "b"], anchor="b", prior_draws=1.0).as_dict()
    assert np.isfinite(ratings["a"]) and ratings["a"] > 300


def test_scaling_fit_recovers_a_line() -> None:
    x = [1.0, 2.0, 3.0, 4.0]
    y = [100.0, 250.0, 400.0, 550.0]
    boot = np.array([[v + d for v in y] for d in np.linspace(-20, 20, 50)])
    boot += np.random.default_rng(0).normal(0, 10, size=boot.shape)
    fit = fit_scaling(x, y, boot)
    assert abs(fit["slope"] - 150.0) < 1e-6
    assert fit["slope_low"] < 150.0 < fit["slope_high"]


def test_marginal_steps_are_paired_and_detect_diminishing_returns() -> None:
    rng = np.random.default_rng(4)
    shared = rng.normal(0, 50, size=400)  # common shift cancels in paired differences
    point = {"a": 0.0, "b": 300.0, "c": 330.0}
    boot = {k: v + shared + rng.normal(0, 5, size=400) for k, v in point.items()}
    cost = {"a": 10.0, "b": 100.0, "c": 1000.0}
    first, second = marginal_steps(["a", "b", "c"], point, boot, cost)
    assert first["gain"] == 300.0 and first["cost_ratio"] == 10.0
    assert first["gain_low"] > 250 and first["p_gain_positive"] == 1.0
    assert abs(first["gain_per_doubling"] - 300 / np.log2(10)) < 0.1
    assert second["p_smaller_than_first_step"] == 1.0
    assert "p_smaller_than_first_step" not in first


def test_opening_suite_is_legal_and_white_to_move() -> None:
    suite = openings()
    assert len(suite) == len(OPENING_LINES) == 8
    assert all(o.position.turn == 0 for o in suite)
    assert len({o.fen for o in suite}) == 8


def test_material_lead_and_adjudication() -> None:
    assert material_lead(from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 1")) == 5.0
    record = play(GameSpec(0, "random", "random", 0, seed=1, ply_cap=2))
    assert record["adjudicated"] and record["termination"] == "adjudicated"
    assert abs(material_lead_from(record)) < ADJUDICATION_MARGIN
    assert record["white_score"] == 0.5


def material_lead_from(record: dict[str, object]) -> float:
    from gnn_chess.oracle.board import Move, push

    position = openings()[int(record["opening"])].position  # type: ignore[call-overload]
    for uci in record["moves"]:  # type: ignore[attr-defined]
        position = push(position, Move.from_uci(uci))
    return material_lead(position)


def test_counting_does_not_change_moves() -> None:
    games = [Game.from_position(o.position) for o in openings()[:3]]
    plain = [BY_NAME["gnn-h2"].build(0).select_move(g) for g in games]
    counted = []
    for g in games:
        agent = BY_NAME["gnn-h2"].build(0)
        with measure() as m:
            counted.append(agent.select_move(g))
        assert m.evaluations > 0 and m.generations > 0 and m.seconds > 0
    assert plain == counted


def test_player_registry_is_declared() -> None:
    assert DEPTH_FAMILY == ("gnn-h1", "gnn-h2", "gnn-h3", "gnn-h4")
    assert [BY_NAME[n].horizon for n in DEPTH_FAMILY] == [1, 2, 3, 4]
    assert len({p.name for p in PLAYERS}) == len(PLAYERS)


def test_small_tournament_runs_and_rates() -> None:
    specs = schedule(
        pairings(("random", "greedy", "gnn-h1"), (), ()), opening_indices=[0], ply_cap=10
    )
    assert len(specs) == 6
    records = run(specs, workers=1)
    assert [r["index"] for r in records] == sorted(r["index"] for r in records)
    summary = elo.summarise(records, ["random", "greedy", "gnn-h1"], anchor="random", samples=20)
    by_player = {row["player"]: row for row in summary["ratings"]}
    assert by_player["random"]["elo"] == 0.0
    assert all(
        r["compute"]["white"]["moves"] + r["compute"]["black"]["moves"] == r["plies"]
        for r in records
    )


@pytest.mark.slow
def test_family_players_build_and_move() -> None:
    game = Game.from_position(openings()[0].position)
    for name in ("gnn-meta", "gnn-hier", "gnn-tom", "gnn-kl8", "gnn-noepi", "gnn-h3"):
        agent = BY_NAME[name].build(0)
        agent.reset()
        assert agent.select_move(game) in game.legal_moves()


def test_checkpoint_resumes_without_replaying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gnn_chess.rating import tournament

    specs = schedule([("random", "greedy")], opening_indices=[1], ply_cap=6)
    path = tmp_path / "games.partial.jsonl"
    first = run(specs[:1], workers=1, checkpoint=path)

    def refuse(spec: GameSpec) -> dict[str, object]:
        raise AssertionError("replayed a checkpointed game")

    monkeypatch.setattr(tournament, "play", refuse)
    assert run(specs[:1], workers=1, checkpoint=path) == first
    with pytest.raises(AssertionError):
        run(specs, workers=1, checkpoint=path)
    assert len(tournament.read_jsonl(path)) == 1
