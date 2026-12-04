"""CLI and UCI interfaces."""

from __future__ import annotations

import json
import sys

import pytest

from gnn_chess.cli import main
from gnn_chess.engines.uci import ENGINE_NAME, UCIEngine
from gnn_chess.oracle import Move, legal_moves, starting_position
from gnn_chess.oracle.board import push


def test_cli_perft(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["perft", "--depth", "2"]) == 0
    assert capsys.readouterr().out.strip().endswith("400")


def test_cli_analyze(capsys: pytest.CaptureFixture[str]) -> None:
    fen = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
    assert main(["analyze", "--fen", fen, "--top", "3"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["moves"][0]["san"] == "Ra8#"
    assert set(report["moves"][0]) >= {"G", "expected_cost", "epistemic", "outcome"}


def test_cli_generate_check(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["generate", "--check"]) == 0


def test_cli_hexapawn(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["hexapawn", "--games", "20"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["black_vs_perfect"]["wins"] == 20
    assert report["white_vs_perfect"]["wins"] == 0


def test_cli_play_writes_pgn(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        main(
            [
                "play",
                "--white",
                "random",
                "--black",
                "greedy",
                "--max-plies",
                "10",
                "--out",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert (tmp_path / "game_001.pgn").is_file()
    assert json.loads((tmp_path / "summary.json").read_text())[0]["plies"] == 10


def test_uci_shim_through_the_leased_runner() -> None:
    with UCIEngine([sys.executable, "-m", "gnn_chess.cli", "uci"], timeout=60) as engine:
        assert engine.name == ENGINE_NAME
        best, info = engine.best_move(moves=["e2e4"], go="go movetime 100")
        after = push(starting_position(), Move.from_uci("e2e4"))
        assert Move.from_uci(best) in legal_moves(after)
        assert info and "epistemic" in info[0]
