"""Chess-side complexity: branching, game length, perft growth, game-tree estimates.

Branching statistics are computed with the repository's rules oracle and, when
the test-only python-chess package is installed, recomputed independently with
it on the same move sequences; the two must coincide.
"""

from __future__ import annotations

import importlib.util
import math
import random
from typing import Any

import numpy as np

from gnn_chess.complexity.references import MAX_LEGAL_MOVES, MAX_MOVES_FEN
from gnn_chess.oracle.board import from_fen, legal_moves
from gnn_chess.oracle.game import Game


def python_chess_available() -> bool:
    return importlib.util.find_spec("chess") is not None


def random_games(games: int, seed: int, max_plies: int = 400) -> list[dict[str, Any]]:
    """Seeded uniform-random games: legal-move counts at every ply, both oracles."""
    rng = random.Random(seed)
    reference = python_chess_available()
    out: list[dict[str, Any]] = []
    for _ in range(games):
        game = Game()
        board = None
        if reference:
            import chess

            board = chess.Board()
        counts: list[int] = []
        reference_counts: list[int] = []
        while game.outcome() is None and game.ply() < max_plies:
            moves = game.legal_moves()
            counts.append(len(moves))
            if board is not None:
                reference_counts.append(board.legal_moves.count())
            move = rng.choice(moves)
            game.push(move)
            if board is not None:
                import chess

                board.push(chess.Move.from_uci(move.uci()))
        outcome = game.outcome()
        out.append(
            {
                "plies": game.ply(),
                "counts": counts,
                "reference_counts": reference_counts if board is not None else None,
                "termination": outcome.termination if outcome else "ply cap",
            }
        )
    return out


def agent_games(games: int, max_plies: int) -> list[dict[str, Any]]:
    """GNN full-board agent self-play (horizon 2): legal-move counts at every ply."""
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.play.match import play_game

    out: list[dict[str, Any]] = []
    for index in range(games):
        white = GNNChessAgent.from_model(selection="sample", seed=2 * index, name="gnn-w")
        black = GNNChessAgent.from_model(selection="sample", seed=2 * index + 1, name="gnn-b")
        record = play_game(white, black, max_plies=max_plies)
        game = Game()
        counts: list[int] = []
        for move in record.pgn.root.mainline_moves():
            counts.append(len(game.legal_moves()))
            game.push(move)
        out.append(
            {
                "plies": record.plies,
                "counts": counts,
                "termination": record.outcome.termination if record.outcome else "ply cap",
            }
        )
    return out


def summarise(samples: list[dict[str, Any]], key: str = "counts") -> dict[str, Any]:
    counts = [c for s in samples for c in (s[key] or [])]
    plies = [s["plies"] for s in samples]
    if not counts:
        return {"positions": 0}
    b = float(np.mean(counts))
    length = float(np.mean(plies))
    histogram = np.bincount(np.asarray(counts, dtype=int), minlength=1)
    terminations: dict[str, int] = {}
    for s in samples:
        terminations[s["termination"]] = terminations.get(s["termination"], 0) + 1
    return {
        "games": len(samples),
        "positions": len(counts),
        "mean_branching": round(b, 3),
        "median_branching": float(np.median(counts)),
        "max_branching": int(max(counts)),
        "mean_game_plies": round(length, 1),
        "median_game_plies": float(np.median(plies)),
        "game_tree_log10": round(length * math.log10(b), 1) if b > 1 else 0.0,
        "per_move_pair_log10": round(2 * math.log10(b), 3) if b > 1 else 0.0,
        "histogram": histogram.tolist(),
        "game_lengths": plies,
        "terminations": terminations,
    }


def max_moves_check() -> dict[str, Any]:
    """Both oracles agree that the known record position has 218 legal moves."""
    ours = len(legal_moves(from_fen(MAX_MOVES_FEN)))
    theirs = None
    if python_chess_available():
        import chess

        theirs = chess.Board(MAX_MOVES_FEN).legal_moves.count()
    return {
        "fen": MAX_MOVES_FEN,
        "oracle": ours,
        "python_chess": theirs,
        "expected": MAX_LEGAL_MOVES,
    }


def perft_growth() -> list[dict[str, Any]]:
    """Effective branching N_{d+1}/N_d of the reference perft counts (verified in V)."""
    from gnn_chess.oracle.perft import REFERENCE_PERFT

    rows = []
    for name, (_, counts) in REFERENCE_PERFT.items():
        ratios = [round(counts[d + 1] / counts[d], 3) for d in range(len(counts) - 1)]
        rows.append({"position": name, "counts": list(counts), "effective_branching": ratios})
    return rows
