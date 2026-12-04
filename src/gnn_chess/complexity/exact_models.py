"""Exact-model scaling: enumerated and solved state spaces."""

from __future__ import annotations

from typing import Any


def exact_sizes(quick: bool) -> dict[str, Any]:
    from gnn_chess.endgames.binding import _packaged_table
    from gnn_chess.variants import hexapawn as hx
    from gnn_chess.variants import minichess as mc

    states = hx.reachable_states()
    hexapawn = {
        "reachable_positions": len(states),
        "nonterminal_positions": sum(1 for s in states if hx.winner(s) is None),
    }
    endgames: dict[str, Any] = {}
    for material in ("KQK", "KRK", "KPK"):
        stats = _packaged_table(material).stats()
        endgames[material] = {
            "raw_indices": 2 * 64**3,
            "canonical_positions": stats["canonical_positions"],
            "white_to_move": stats["white_to_move"],
            "white_wins": stats["white_wins"],
            "max_white_moves": stats["max_white_moves"],
        }
    depths = 4 if quick else 5
    counts = [mc.perft(mc.start(), d) for d in range(1, depths + 1)]
    minichess = {
        "perft": counts,
        "effective_branching": [
            round(counts[i + 1] / counts[i], 3) for i in range(len(counts) - 1)
        ],
        "source": "self-computed (no published reference found; see docs/minichess.md)",
    }
    return {"hexapawn": hexapawn, "endgames": endgames, "minichess": minichess}
