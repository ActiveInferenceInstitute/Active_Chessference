"""PGN round trips: headers, comments, NAGs and variations (spec §16.1)."""

from __future__ import annotations

import pytest

from gnn_chess.oracle import Move
from gnn_chess.oracle.pgn import MAX_PGN_BYTES, new_game, read_pgn, write_pgn

SAMPLE = """[Event "Test"]
[Site "?"]
[Date "2026.12.01"]
[Round "1"]
[White "A"]
[Black "B"]
[Result "1-0"]
[Annotator "gnn-chess"]

{ Opening comment } 1. e4 $1 { King pawn } 1... e5 (1... c5 2. Nf3 (2. c3) 2... d6)
2. Nf3 Nc6 3. Bb5!? a6 1-0
"""


def test_reads_comments_nags_and_variations() -> None:
    game = read_pgn(SAMPLE)
    assert game.headers["Annotator"] == "gnn-chess"
    assert game.root.starting_comment == "Opening comment"
    first = game.root.variations[0]
    assert first.move == Move.from_uci("e2e4")
    assert first.nags == [1] and first.comment == "King pawn"
    reply = first.variations
    assert [node.move.uci() for node in reply if node.move] == ["e7e5", "c7c5"]
    sicilian = reply[1]
    assert [n.move.uci() for n in sicilian.variations if n.move] == ["g1f3", "c2c3"]
    nf3 = sicilian.variations[0]
    assert [n.move.uci() for n in nf3.variations if n.move] == ["d7d6"]
    moves = [m.uci() for m in game.root.mainline_moves()]
    assert moves == ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]
    assert game.root.mainline()[4].nags == [5]


def test_write_read_write_is_stable() -> None:
    text = write_pgn(read_pgn(SAMPLE))
    assert write_pgn(read_pgn(text)) == text


def test_start_position_header_roundtrip() -> None:
    from gnn_chess.oracle import from_fen

    start = from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
    game = new_game(start=start, White="x")
    game.root.add_variation(Move.from_uci("e2e4"), comment="push")
    game.headers["Result"] = "*"
    back = read_pgn(write_pgn(game))
    assert back.headers["SetUp"] == "1"
    assert back.root.mainline_moves() == [Move.from_uci("e2e4")]
    assert back.root.mainline()[0].comment == "push"


def test_rejects_oversized_and_malformed_input() -> None:
    with pytest.raises(ValueError):
        read_pgn("x" * (MAX_PGN_BYTES + 1))
    with pytest.raises(ValueError):
        read_pgn("1. e4 e5 2. Qh5 Ke3 *")
    with pytest.raises(ValueError):
        read_pgn("1. e4 (1. d4 *")
