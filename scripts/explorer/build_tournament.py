"""Build the self-contained tournament explorer: output/web/tournament_explorer.html.

Reads the rated games (``output/tournament/games.jsonl`` from E12 and, when
present, ``output/tournament/dimension_games.jsonl`` from E14) and the ratings in
``output/results.json``. Every game is replayed through the rules oracle from
its opening, so the page carries SAN and board placements that the oracle
produced, not text copied from elsewhere.

    uv run --locked --no-sync python scripts/explorer/build_tournament.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "web" / "tournament_explorer.html"


def _replay(record: dict[str, Any], openings: Any) -> dict[str, Any]:
    from gnn_chess.oracle.board import push, to_fen
    from gnn_chess.oracle.notation import parse_uci, san

    position = openings[int(record["opening"])].position
    boards, sans = [to_fen(position).split()[0]], []
    for text in record["moves"]:
        move = parse_uci(position, text)
        sans.append(san(position, move))
        position = push(position, move)
        boards.append(to_fen(position).split()[0])
    compute = record["compute"]

    def per_move(side: str) -> float:
        c = compute[side]
        return round(float(c["evaluations"]) / max(int(c["moves"]), 1), 1)

    return {
        "w": record["white"],
        "b": record["black"],
        "s": record["white_score"],
        "t": record["termination"],
        "adj": bool(record["adjudicated"]),
        "o": int(record["opening"]),
        "ev": [per_move("white"), per_move("black")],
        "uci": list(record["moves"]),
        "san": sans,
        "boards": boards,
    }


def build() -> dict[str, Any]:
    from gnn_chess.rating.openings import openings
    from gnn_chess.rating.players import BY_NAME
    from gnn_chess.rating.tournament import read_jsonl

    ops = openings()
    results = json.loads((ROOT / "output" / "results.json").read_text(encoding="utf-8"))
    experiments = results["experiments"]
    e12 = experiments["E12"]["result"]
    e14 = experiments.get("E14", {}).get("result")
    files = [ROOT / "output" / "tournament" / "games.jsonl"]
    grid = ROOT / "output" / "tournament" / "dimension_games.jsonl"
    if e14 is not None and grid.exists():
        files.append(grid)
    records = [r for path in files for r in read_jsonl(path)]
    ratings = e14["joint_ratings"] if e14 is not None else e12["ratings"]
    compute: dict[str, Any] = dict(e12["compute"])
    if e14 is not None:
        compute.update(e14["compute"])  # joint fit: every player's measured cost
    players = [r["player"] for r in ratings]
    return {
        "ratings": ratings,
        "players": {
            name: {
                "group": BY_NAME[name].group,
                "description": BY_NAME[name].description,
                "evaluations_per_move": compute.get(name, {}).get("evaluations_per_move", 0),
                "horizon": BY_NAME[name].horizon,
            }
            for name in players
        },
        "openings": [{"name": o.name, "line": o.san} for o in ops],
        "games": [_replay(r, ops) for r in records],
        "protocol": e12["protocol"],
        "provenance": {
            "e12_commit": experiments["E12"]["environment"]["commit"],
            "e14_commit": experiments["E14"]["environment"]["commit"] if e14 is not None else None,
            "joint": e14 is not None,
        },
    }


def main() -> int:
    data = build()
    template = (Path(__file__).parent / "tournament_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(template.replace("__DATA__", payload), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size} bytes, {len(data['games'])} games)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
