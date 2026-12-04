"""V: rules-oracle validation receipt (perft against references and python-chess)."""

from __future__ import annotations

import importlib.util
import random

from gnn_chess.experiments import Experiment, Result, table


def run(quick: bool) -> Result:
    from gnn_chess.oracle import Game, from_fen, perft, san, to_fen
    from gnn_chess.oracle.perft import REFERENCE_PERFT

    rows: list[Result] = []
    for name, (fen, counts) in REFERENCE_PERFT.items():
        position = from_fen(fen)
        for depth, expected in enumerate(counts, 1):
            if quick and expected > 10_000:
                continue
            got = perft(position, depth)
            rows.append(
                {
                    "position": name,
                    "depth": depth,
                    "nodes": got,
                    "reference": expected,
                    "match": got == expected,
                }
            )
    differential: Result = {"available": False}
    if importlib.util.find_spec("chess") is not None:  # optional development oracle
        import chess

        rng = random.Random(1)
        games = 10 if quick else 200
        plies = mismatches = 0
        for _ in range(games):
            game, board = Game(), chess.Board()
            while game.outcome() is None:
                ours = sorted(m.uci() for m in game.legal_moves())
                theirs = sorted(m.uci() for m in board.legal_moves)
                mismatches += ours != theirs or to_fen(game.position) != board.fen()
                move = rng.choice(game.legal_moves())
                reference = chess.Move.from_uci(move.uci())
                mismatches += san(game.position, move) != board.san(reference)
                game.push(move)
                board.push(reference)
                plies += 1
        differential = {
            "available": True,
            "games": games,
            "plies": plies,
            "mismatches": mismatches,
            "reference": f"python-chess {chess.__version__}",
        }
    return {
        "perft": rows,
        "perft_nodes": {f"{r['position']}_d{r['depth']}": r["nodes"] for r in rows},
        "perft_checks": len(rows),
        "all_perft_match": all(r["match"] for r in rows),
        "differential": differential,
    }


def render(result: Result) -> list[str]:
    body = [
        [r["position"], r["depth"], r["nodes"], r["reference"], "yes" if r["match"] else "NO"]
        for r in result["perft"]
    ]
    d = result["differential"]
    lines = table(["Position", "Depth", "Nodes", "Reference", "Match"], body, "lrrrl")
    if d.get("available"):
        lines += [
            "",
            f"Differential check against {d['reference']}: {d['games']} random games, "
            f"{d['plies']} plies; legal-move sets, FEN and SAN compared at every ply: "
            f"{d['mismatches']} mismatches.",
        ]
    return lines


EXPERIMENT = Experiment("V", "Rules-oracle validation", run, render, order=0)
