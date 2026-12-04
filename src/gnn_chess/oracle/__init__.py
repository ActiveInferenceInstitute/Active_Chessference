"""Rules oracle: positions, legal moves, notation, PGN and perft."""

from gnn_chess.oracle.board import (
    BLACK,
    STARTING_FEN,
    WHITE,
    Move,
    Position,
    from_fen,
    in_check,
    legal_moves,
    push,
    starting_position,
    to_fen,
)
from gnn_chess.oracle.game import Game, Outcome, position_outcome
from gnn_chess.oracle.interface import RulesOracle, StandardOracle, oracle_hash
from gnn_chess.oracle.notation import parse_san, parse_uci, san
from gnn_chess.oracle.perft import REFERENCE_PERFT, perft

__all__ = [
    "BLACK",
    "REFERENCE_PERFT",
    "STARTING_FEN",
    "WHITE",
    "Game",
    "Move",
    "Outcome",
    "Position",
    "RulesOracle",
    "StandardOracle",
    "from_fen",
    "in_check",
    "legal_moves",
    "oracle_hash",
    "parse_san",
    "parse_uci",
    "perft",
    "position_outcome",
    "push",
    "san",
    "starting_position",
    "to_fen",
]
