"""E12: rated tournament of baselines, synthetic types and GNN agents (internal Elo).

Writes every game to ``output/tournament/games.jsonl`` (``games_quick.jsonl``
in quick mode) and the bootstrap ratings to ``bootstrap.json`` beside it; the
receipt keeps the summary. Ratings are Bradley-Terry on the Elo scale with the
random mover at 0: internal to this player pool, not FIDE Elo.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from gnn_chess.experiments import Experiment, Result, table

ROOT = Path(__file__).resolve().parents[3]
QUICK_PLAYERS = ("random", "greedy", "gnn-h1", "gnn-h2")


def paths(quick: bool) -> tuple[Path, Path]:
    base = ROOT / "output" / "tournament"
    suffix = "_quick" if quick else ""
    return base / f"games{suffix}.jsonl", base / f"bootstrap{suffix}.json"


def players_in(records: list[dict[str, object]]) -> list[str]:
    from gnn_chess.rating.players import PLAYERS

    used = {str(r["white"]) for r in records} | {str(r["black"]) for r in records}
    return [p.name for p in PLAYERS if p.name in used]


def per_player_compute(records: list[dict[str, object]]) -> dict[str, Result]:
    out: dict[str, Result] = {}
    for r in records:
        compute = r["compute"]
        assert isinstance(compute, dict)
        for side in ("white", "black"):
            name = str(r[side])
            c = compute[side]
            acc = out.setdefault(
                name, {"moves": 0, "evaluations": 0, "generations": 0, "seconds": 0.0}
            )
            acc["moves"] += int(c["moves"])
            acc["evaluations"] += int(c["evaluations"])
            acc["generations"] += int(c["generations"])
            acc["seconds"] += float(c["seconds"])
    for acc in out.values():
        moves = max(int(acc["moves"]), 1)
        acc["evaluations_per_move"] = round(acc["evaluations"] / moves, 2)
        acc["generations_per_move"] = round(acc["generations"] / moves, 3)
        acc["seconds_per_move"] = round(acc["seconds"] / moves, 5)
        acc["seconds"] = round(acc["seconds"], 2)
    return out


def run(quick: bool) -> Result:
    from gnn_chess.rating import elo
    from gnn_chess.rating.tournament import (
        ADJUDICATION_MARGIN,
        ANCHORS,
        CORE,
        EXTRAS,
        PLY_CAP,
        pairings,
        read_jsonl,
        schedule,
        write_jsonl,
    )
    from gnn_chess.rating.tournament import (
        run as run_games,
    )

    if quick:
        pairs = pairings(QUICK_PLAYERS, (), ())
        specs = schedule(pairs, opening_indices=[0], ply_cap=12)
        workers, samples = 2, 50
    else:
        pairs = pairings()
        specs = schedule(pairs)
        workers, samples = 4, 1000
    games_path, boot_path = paths(quick)
    checkpoint = games_path.with_suffix(".partial.jsonl")
    resumed = len(read_jsonl(checkpoint)) if checkpoint.exists() else 0
    start = time.perf_counter()
    records = run_games(specs, workers=workers, checkpoint=checkpoint)
    wall = time.perf_counter() - start
    write_jsonl(records, games_path)
    checkpoint.unlink()
    players = players_in(records)
    summary = elo.summarise(records, players, anchor="random", samples=samples)
    boot = summary.pop("bootstrap_elo")
    boot_path.write_text(json.dumps(boot, sort_keys=True) + "\n", encoding="utf-8")
    decided = [r for r in records if not r["adjudicated"]]
    without = elo.fit(decided, players, anchor="random")
    as_draws = [{**r, "white_score": 0.5} if r["adjudicated"] else r for r in records]
    draws_fit = elo.fit(as_draws, players, anchor="random")
    terminations: dict[str, int] = {}
    for r in records:
        terminations[str(r["termination"])] = terminations.get(str(r["termination"]), 0) + 1
    return {
        "protocol": {
            "pairings": len(pairs),
            "games": len(records),
            "openings": len({r["opening"] for r in records}),
            "ply_cap": specs[0].ply_cap,
            "adjudication_margin_pawns": ADJUDICATION_MARGIN,
            "core": list(CORE) if not quick else list(QUICK_PLAYERS),
            "extras": [] if quick else list(EXTRAS),
            "anchors": [] if quick else list(ANCHORS),
            "default_ply_cap": PLY_CAP,
            "workers": workers,
        },
        "wall_seconds": round(wall, 1),
        "resumed_games": resumed,
        "move_seconds_total": round(
            sum(float(r["compute"][s]["seconds"]) for r in records for s in ("white", "black")), 1
        ),
        "terminations": terminations,
        "adjudicated_games": sum(1 for r in records if r["adjudicated"]),
        "games_file": str(games_path.relative_to(ROOT)),
        "bootstrap_file": str(boot_path.relative_to(ROOT)),
        **summary,
        "sensitivity": {
            "without_adjudicated": {k: round(v, 1) for k, v in without.as_dict().items()},
            "adjudicated_as_draws": {k: round(v, 1) for k, v in draws_fit.as_dict().items()},
        },
        "compute": per_player_compute(records),
    }


def _resumed(result: Result) -> str:
    n = int(result.get("resumed_games", 0))
    return f"; {n} games resumed from an interrupted run" if n else ""


def render(result: Result) -> list[str]:
    p = result["protocol"]
    compute = result["compute"]
    rows = [
        [
            r["rank"],
            r["player"],
            r["elo"],
            f"[{r['low']}, {r['high']}]",
            r["games"],
            r["score"],
            r.get("los_vs_next", "—"),
            compute[r["player"]]["evaluations_per_move"],
            compute[r["player"]]["seconds_per_move"],
        ]
        for r in result["ratings"]
    ]
    sens = result["sensitivity"]
    sens_rows = [
        [name, sens["without_adjudicated"][name], sens["adjudicated_as_draws"][name]]
        for name in result["players"]
    ]
    return [
        f"{p['games']} games over {p['pairings']} pairings ({p['openings']} openings, both "
        f"colours), ply cap {p['ply_cap']} after the opening, adjudication at a material lead "
        f"of {p['adjudication_margin_pawns']} pawns ({result['adjudicated_games']} games "
        f"adjudicated); {p['workers']} worker processes, {result['wall_seconds']} s wall time "
        f"({result.get('move_seconds_total', '—')} s spent choosing moves in total"
        f"{_resumed(result)}).",
        "",
        "Bradley-Terry ratings on the Elo scale, random mover = 0, with one virtual draw per "
        f"pairing; 95% intervals from {result['bootstrap_samples']} bootstrap resamples of games "
        "within pairings. LOS is the bootstrap probability of out-rating the next player. "
        "These are internal ratings in this pool, not FIDE Elo. 'Positions evaluated' counts "
        "feature-vector evaluations (the planner's leaf and reply evaluations, and the typed "
        "samplers' move scoring); the greedy and random movers compute no features.",
        "",
        *table(
            [
                "Rank",
                "Player",
                "Elo",
                "95% interval",
                "Games",
                "Score",
                "LOS vs next",
                "Positions evaluated / move",
                "Seconds / move",
            ],
            rows,
            "rlrlrrrrr",
        ),
        "",
        "Sensitivity of the point ratings to adjudication:",
        "",
        *table(["Player", "Without adjudicated games", "Adjudicated games as draws"], sens_rows),
        "",
        "Terminations: "
        + ", ".join(f"{k} {v}" for k, v in sorted(result["terminations"].items()))
        + ".",
    ]


EXPERIMENT = Experiment("E12", "Rated tournament (internal Elo)", run, render, order=12)
