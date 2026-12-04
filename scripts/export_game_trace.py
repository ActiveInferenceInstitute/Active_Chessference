"""Export seeded GNN-agent games as a JSON trace for the game explorer page.

Each agent move records the position, the ranked EFE decomposition of the top
candidates, the outcome forecast and the opponent-type posterior; each opponent
move records its likelihood under every type and the posterior after it.

    uv run --locked --no-sync python scripts/export_game_trace.py --out output/web/game_trace.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAMES = (("tactician", 3, 7), ("materialist", 1, 3), ("uniform", 0, 5))


def trace(type_name: str, type_index: int, seed: int, max_plies: int) -> dict[str, object]:
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.oracle.board import to_fen
    from gnn_chess.oracle.game import Game
    from gnn_chess.oracle.notation import san
    from gnn_chess.play.agents import TypedOpponent

    agent = GNNChessAgent.from_model()
    opponent = TypedOpponent(agent.params.types, type_index, seed=seed)
    game = Game()
    plies: list[dict[str, object]] = []
    while game.outcome(claim_draws=True) is None and game.ply() < max_plies:
        before = game.position
        fen = to_fen(before)
        if game.turn == 0:
            move = agent.select_move(game)
            decision = agent.decisions[-1]
            top = []
            for ev in decision.evaluations[:6]:
                e = ev.efe
                top.append(
                    {
                        "uci": ev.move.uci(),
                        "san": san(before, ev.move),
                        "G": round(ev.G, 4),
                        "cost": round(e.expected_cost, 4),
                        "epistemic": round(e.epistemic, 4),
                        "future": round(e.future, 4),
                        "risk": round(e.risk, 4),
                        "eval": round(ev.evaluation, 2),
                        "outcome": [round(float(p), 4) for p in ev.outcome],
                        "q": round(ev.probability, 4),
                    }
                )
            plies.append(
                {
                    "side": "agent",
                    "fen": fen,
                    "uci": move.uci(),
                    "san": decision.san,
                    "candidates": len(decision.evaluations),
                    "top": top,
                    "belief": [round(float(b), 4) for b in decision.belief],
                }
            )
            game.push(move)
        else:
            move = opponent.select_move(game)
            move_san = san(before, move)
            game.push(move)
            obs = agent.observe(before, move, game.ply() - 1)
            plies.append(
                {
                    "side": "opponent",
                    "fen": fen,
                    "uci": move.uci(),
                    "san": move_san,
                    "likelihood": [round(float(x), 5) for x in obs.likelihood],
                    "belief": [round(float(b), 4) for b in obs.posterior],
                }
            )
    outcome = game.outcome(claim_draws=True)
    return {
        "opponent": type_name,
        "seed": seed,
        "types": list(agent.type_names),
        "final_fen": to_fen(game.position),
        "result": outcome.result() if outcome else "*",
        "termination": outcome.termination if outcome else "ply limit",
        "plies": plies,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="output/web/game_trace.json")
    parser.add_argument("--max-plies", type=int, default=80)
    args = parser.parse_args(argv)
    from gnn_chess import __version__
    from gnn_chess.models import manifest

    data = {
        "schema": "gnn-chess-game-trace/v1",
        "package": __version__,
        "model_sha256": manifest()["models"]["full_board_m5"]["sha256"],
        "games": [trace(n, k, s, args.max_plies) for n, k, s in GAMES],
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size} bytes)")
    for g in data["games"]:
        print(g["opponent"], g["result"], g["termination"], len(g["plies"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
