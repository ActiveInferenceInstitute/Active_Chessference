"""M12 learning: beta MLE, habits, calibration metrics, CLI and the M12 document."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gnn_chess.cli import main
from gnn_chess.gnn.families import check
from gnn_chess.gnn.minichess_binding import bind_learning
from gnn_chess.learn.calibration import calibration
from gnn_chess.learn.corpus import MoveRecord, mainline, move_records, read_games, split_pgn
from gnn_chess.learn.habit import dirichlet_posterior, learn_habits, position_key
from gnn_chess.learn.opponent import bootstrap_interval, fit_beta, fit_conditional_logit
from gnn_chess.models import load
from gnn_chess.oracle import starting_position


def _synthetic(beta: float, n: int, seed: int) -> list[MoveRecord]:
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n):
        utilities = rng.normal(size=(12, 2))
        z = beta * utilities[:, 0]
        p = np.exp(z - z.max())
        p /= p.sum()
        records.append(MoveRecord(i // 10, i % 10, utilities, int(rng.choice(12, p=p))))
    return records


def test_beta_mle_recovers_a_known_precision() -> None:
    records = _synthetic(2.0, 800, seed=1)
    fit = fit_beta(records, np.array([1.0, 0.0]), (0.0, 20.0))
    assert abs(fit.beta - 2.0) < 0.3
    assert fit.standard_error is not None and fit.standard_error < 0.3
    lo, hi = bootstrap_interval(records, np.array([1.0, 0.0]), (0.0, 20.0), samples=30)
    assert lo < fit.beta < hi


def test_beta_mle_respects_bounds_and_zero_signal() -> None:
    records = _synthetic(0.0, 300, seed=2)
    fit = fit_beta(records, np.array([-1.0, 0.0]), (0.0, 20.0))
    assert fit.beta < 0.5
    theta = fit_conditional_logit(_synthetic(1.5, 600, seed=3))
    assert abs(theta[0] - 1.5) < 0.35 and abs(theta[1]) < 0.35


def test_calibration_metrics() -> None:
    perfect = calibration([[1.0, 0.0], [0.0, 1.0]], [0, 1], bins=5)
    assert perfect.ece == 0.0 and perfect.brier == 0.0 and perfect.accuracy == 1.0
    report = calibration([[0.8, 0.2]] * 10, [0] * 8 + [1] * 2, bins=10)
    assert report.ece == pytest.approx(0.0, abs=1e-12)
    assert report.brier == pytest.approx(0.8 * (0.2**2 * 2) + 0.2 * (0.8**2 * 2))
    with pytest.raises(ValueError):
        calibration([[0.5, 0.6]], [0])


def test_dirichlet_posterior() -> None:
    from collections import Counter

    post = dirichlet_posterior(Counter({"e2e4": 3}), ["d2d4", "e2e4"], alpha=1.0)
    assert post == {"d2d4": 0.2, "e2e4": 0.8}
    with pytest.raises(ValueError):
        dirichlet_posterior(Counter({"e2e5": 1}), ["e2e4"], 1.0)


PGN = """[Event "a"]
[Result "*"]

1. e4 e5 2. Nf3 *

[Event "b"]
[Result "*"]

1. e4 c5 *

[Event "c"]
[Result "*"]

1. d4 d5 *
"""


def test_corpus_split_records_and_habits() -> None:
    assert len(list(split_pgn(PGN))) == 3
    games = [mainline(g) for g in read_games(PGN)]
    records = move_records(games, side=0)
    assert len(records) == 4
    habits = learn_habits(games, plies=2, alpha=1.0)
    first = habits[position_key(starting_position())]
    assert first["e2e4"] == pytest.approx(3 / 23) and sum(first.values()) == pytest.approx(1.0)


def test_learn_cli(tmp_path: Path) -> None:
    pgn = tmp_path / "games.pgn"
    pgn.write_text(PGN)
    assert main(["learn", "--pgn", str(pgn), "--target", "habit", "--out", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "habit.json").read_text())["games"] == 3
    assert (
        main(
            [
                "learn",
                "--pgn",
                str(pgn),
                "--target",
                "opponent",
                "--out",
                str(tmp_path),
                "--bootstrap",
                "10",
            ]
        )
        == 0
    )
    report = json.loads((tmp_path / "opponent.json").read_text())
    assert [t["name"] for t in report["types"]] == list(
        bind_learning(load("learning_m12")).type_names
    )
    assert sum(t["posterior"] for t in report["types"]) == pytest.approx(1.0, abs=1e-3)


def test_learning_document_conforms() -> None:
    assert check(load("learning_m12")) == []
    config = bind_learning(load("learning_m12"))
    assert config.habit_alpha > 0 and config.beta_bounds[0] < config.beta_bounds[1]


def test_e10_quick_runs() -> None:
    from gnn_chess.experiments import discover

    result = discover()["E10"].run(True)
    assert {"beta_recovery", "habit_recovery", "calibration"} <= set(result)
    assert all(rep["moves"] > 0 for row in result["beta_recovery"] for rep in row["replicates"])
