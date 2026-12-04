"""Rules oracle: perft, FEN, SAN/UCI, outcomes (GCH-VAL-001, GCH-ENC-001..004)."""

from __future__ import annotations

import pytest

from gnn_chess.oracle import Game, Move, from_fen, legal_moves, perft, san, to_fen
from gnn_chess.oracle.board import push, starting_position
from gnn_chess.oracle.game import (
    CHECKMATE,
    FIFTY_MOVES,
    INSUFFICIENT_MATERIAL,
    STALEMATE,
    THREEFOLD_REPETITION,
    position_outcome,
)
from gnn_chess.oracle.interface import RulesOracle, StandardOracle, oracle_hash
from gnn_chess.oracle.notation import parse_san, parse_uci
from gnn_chess.oracle.perft import REFERENCE_PERFT, divide

FAST_CASES = [
    (name, depth, count)
    for name, (_, counts) in REFERENCE_PERFT.items()
    for depth, count in enumerate(counts, 1)
    if count <= 100_000
]


@pytest.mark.parametrize(("name", "depth", "count"), FAST_CASES)
def test_perft_matches_reference(name: str, depth: int, count: int) -> None:
    assert perft(from_fen(REFERENCE_PERFT[name][0]), depth) == count


@pytest.mark.slow
@pytest.mark.parametrize("name", ["initial", "position3"])
def test_perft_depth_four(name: str) -> None:
    fen, counts = REFERENCE_PERFT[name]
    assert perft(from_fen(fen), 4) == counts[3]


def test_divide_sums_to_perft() -> None:
    position = from_fen(REFERENCE_PERFT["kiwipete"][0])
    assert sum(divide(position, 2).values()) == perft(position, 2)


def test_legal_moves_are_sorted_uci() -> None:
    moves = [m.uci() for m in legal_moves(starting_position())]
    assert moves == sorted(moves)
    assert len(moves) == 20


def test_push_is_pure() -> None:
    start = starting_position()
    after = push(start, Move.from_uci("e2e4"))
    assert to_fen(start) == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    assert to_fen(after, en_passant="fen").split()[3] == "e3"
    # Legal convention omits an en passant square nobody can use.
    assert to_fen(after).split()[3] == "-"


def test_fen_roundtrip_on_sample(sample_positions: list) -> None:
    for position in sample_positions:
        assert to_fen(from_fen(to_fen(position))) == to_fen(position)


def test_castling_rights_are_cleaned_and_updated() -> None:
    # Rights without the rook on its square are dropped on parse.
    assert to_fen(from_fen("4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1")).split()[2] == "-"
    position = from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    after = push(position, Move.from_uci("h1h8"))  # rook takes rook: both kingside rights go
    assert to_fen(after).split()[2] == "Qq"
    assert {"e1g1", "e1c1"} <= {m.uci() for m in legal_moves(position)}


def test_castling_through_check_is_illegal() -> None:
    position = from_fen("4k3/8/8/8/8/8/5r2/R3K2R w KQ - 0 1")
    ucis = {m.uci() for m in legal_moves(position)}
    assert "e1g1" not in ucis and "e1c1" in ucis  # the rook on f2 covers f1
    position = from_fen("4kr2/8/8/8/8/8/8/R3K2R w KQ - 0 1")
    ucis = {m.uci() for m in legal_moves(position)}
    assert "e1g1" not in ucis and "e1c1" in ucis


def test_en_passant_and_promotion() -> None:
    position = from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
    assert "e5d6" in {m.uci() for m in legal_moves(position)}
    assert san(position, Move.from_uci("e5d6")) == "exd6"
    position = from_fen("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1")
    promotions = sorted(m.uci() for m in legal_moves(position) if m.from_square == 49)
    assert promotions == ["b7b8b", "b7b8n", "b7b8q", "b7b8r"]
    assert san(position, Move.from_uci("b7b8q")) == "b8=Q+"


def test_pinned_en_passant_is_illegal() -> None:
    # Capturing en passant would expose the white king on the fifth rank.
    position = from_fen("8/8/8/K2pP2r/8/8/8/7k w - d6 0 1")
    assert "e5d6" not in {m.uci() for m in legal_moves(position)}


def test_san_disambiguation_follows_pgn_standard() -> None:
    position = from_fen("4N1k1/1N6/8/8/4NR2/8/3r4/4K3 w - - 39 122")
    assert san(position, Move.from_uci("e4d6")) == "N4d6"
    assert parse_san(position, "N4d6") == Move.from_uci("e4d6")
    position = from_fen("1k6/8/8/8/R6R/8/8/K7 w - - 0 1")
    assert san(position, Move.from_uci("a4d4")) == "Rad4"


def test_parse_uci_rejects_illegal_moves() -> None:
    with pytest.raises(ValueError):
        parse_uci(starting_position(), "e2e5")


@pytest.mark.parametrize(
    ("fen", "termination", "winner"),
    [
        ("6k1/5ppp/8/8/8/8/5PPP/R5K1 b - - 0 1", None, None),
        ("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 1 1", CHECKMATE, 0),
        ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", STALEMATE, None),
        ("8/8/4k3/8/8/2KB4/8/8 w - - 0 1", INSUFFICIENT_MATERIAL, None),
        ("8/8/4k3/8/8/2KN4/8/8 w - - 0 1", INSUFFICIENT_MATERIAL, None),
        ("8/5k2/8/B7/8/8/8/4Kb2 w - - 0 1", None, None),  # opposite-colour bishops
    ],
)
def test_position_outcomes(fen: str, termination: str | None, winner: int | None) -> None:
    outcome = position_outcome(from_fen(fen))
    if termination is None:
        assert outcome is None
    else:
        assert outcome is not None
        assert (outcome.termination, outcome.winner) == (termination, winner)


def test_threefold_and_fifty_move_claims() -> None:
    game = Game()
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
        game.push(Move.from_uci(uci))
    assert game.is_repetition(3)
    assert game.outcome() is None
    outcome = game.outcome(claim_draws=True)
    assert outcome is not None and outcome.termination == THREEFOLD_REPETITION
    fifty = Game.from_position(from_fen("8/8/4k3/8/8/2K5/4R3/8 w - - 100 80"))
    outcome = fifty.outcome(claim_draws=True)
    assert outcome is not None and outcome.termination == FIFTY_MOVES


def test_game_refuses_illegal_moves() -> None:
    with pytest.raises(ValueError):
        Game().push(Move.from_uci("e1e3"))


def test_standard_oracle_implements_protocol() -> None:
    oracle = StandardOracle()
    assert isinstance(oracle, RulesOracle)
    assert oracle.perft(oracle.start(), 2) == 400
    assert oracle.hash == oracle_hash() and oracle.hash.startswith("sha256:")
    with pytest.raises(ValueError):
        oracle.start("chess960")
