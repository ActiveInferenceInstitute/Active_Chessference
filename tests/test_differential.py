"""Differential testing against python-chess (GCH-ENC-003).

python-chess is GPL-3.0-or-later and is used here only as an independent test
oracle; the package never imports it.
"""

from __future__ import annotations

import io
import random

import pytest

chess = pytest.importorskip("chess")
chess_pgn = pytest.importorskip("chess.pgn")

from gnn_chess.oracle import Game, from_fen, san, to_fen  # noqa: E402
from gnn_chess.oracle.perft import REFERENCE_PERFT, perft  # noqa: E402
from gnn_chess.oracle.pgn import new_game, read_pgn, write_pgn  # noqa: E402

TERMINATIONS = {
    chess.Termination.CHECKMATE: "checkmate",
    chess.Termination.STALEMATE: "stalemate",
    chess.Termination.INSUFFICIENT_MATERIAL: "insufficient_material",
    chess.Termination.SEVENTYFIVE_MOVES: "seventyfive_moves",
    chess.Termination.FIVEFOLD_REPETITION: "fivefold_repetition",
}


def _compare_games(games: int, seed: int) -> int:
    rng = random.Random(seed)
    plies = 0
    for _ in range(games):
        game, board = Game(), chess.Board()
        record = new_game()
        node = record.root
        while True:
            ours = [m.uci() for m in game.legal_moves()]
            assert ours == sorted(m.uci() for m in board.legal_moves), board.fen()
            assert to_fen(game.position) == board.fen()
            assert game.is_repetition(3) == board.is_repetition(3)
            outcome, theirs = game.outcome(), board.outcome()
            assert (outcome is None) == (theirs is None), board.fen()
            if outcome is not None and theirs is not None:
                assert outcome.termination == TERMINATIONS[theirs.termination]
                expected = None if theirs.winner is None else (0 if theirs.winner else 1)
                assert outcome.winner == expected
                break
            move = rng.choice(game.legal_moves())
            reference = chess.Move.from_uci(move.uci())
            assert san(game.position, move) == board.san(reference), board.fen()
            node = node.add_variation(move)
            game.push(move)
            board.push(reference)
            plies += 1
        record.headers["Result"] = outcome.result()
        text = write_pgn(record)
        parsed = chess_pgn.read_game(io.StringIO(text))
        assert parsed is not None
        assert [m.uci() for m in parsed.mainline_moves()] == [m.uci() for m in game.moves]
        assert read_pgn(text).root.mainline_moves() == game.moves
    return plies


def test_random_games_agree_with_python_chess() -> None:
    assert _compare_games(12, seed=3) > 500


@pytest.mark.slow
def test_many_random_games_agree_with_python_chess() -> None:
    assert _compare_games(300, seed=1) > 50_000


@pytest.mark.parametrize("name", list(REFERENCE_PERFT))
def test_perft_depth_two_agrees(name: str) -> None:
    fen = REFERENCE_PERFT[name][0]
    board = chess.Board(fen)
    expected = 0
    for move in board.legal_moves:
        board.push(move)
        expected += board.legal_moves.count()
        board.pop()
    assert perft(from_fen(fen), 2) == expected
