"""E14: strength across generative-model dimensions.

E12 rates a pool and E13 fits strength against compute along one axis, the
planning horizon. E14 asks how internal Elo depends on each dimension of the
full-board generative model and its planner, one dimension at a time, with
everything else at the declared values:

* **depth and width:** a horizon x beam grid (h3 with beams 1/1, 2/2 and 8/8;
  h4 with 1/1 and 4/4) beside E12's h3 (4/4) and h4 (2/2), because E12's depth
  family narrows its beams as it deepens;
* **sophistication:** the precision gamma over the agent's own future choices
  (0: it expects to choose uniformly among its beam; declared 16; 64), and
  whether the plan anticipates the belief updates its hypothetical
  observations would cause (sophisticated inference) or holds the current
  belief fixed;
* **epistemic weight:** the weight omega of the opponent-type information
  gain in G (0 is E12's ``gnn-noepi``; 1 is declared; 4, 16, 64);
* **pragmatic composition:** the slope lambda of the evaluation-readout log
  preference against the outcome preference (0, declared 0.3, 1, 3 per pawn).

Every variant is the bound, manifest-checked full-board document with one
declared setting changed and recorded in the player registry. Each new player
meets anchors from E12's pool under E12's protocol (every opening with both
colours, the same ply cap and adjudication), and ratings are fitted jointly
with E12's games, anchored at the random mover, so every point sits on E12's
scale. Requires E12 (full mode) to have been run first.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from gnn_chess.experiments import Experiment, Result, table

ROOT = Path(__file__).resolve().parents[3]

#: (player, horizon, beam) for every grid cell; E12 supplies gnn-h3 and gnn-h4.
GRID: tuple[tuple[str, int, int], ...] = (
    ("gnn-h3-b1", 3, 1),
    ("gnn-h3-b2", 3, 2),
    ("gnn-h3", 3, 4),
    ("gnn-h3-b8", 3, 8),
    ("gnn-h4-b1", 4, 1),
    ("gnn-h4", 4, 2),
    ("gnn-h4-b4", 4, 4),
)
#: One-dimensional sweeps: the axis, the reference (declared) player and its points.
SWEEPS: dict[str, dict[str, Any]] = {
    "depth": {
        "axis": "planning horizon (plies)",
        "reference": "gnn-h2",
        "points": [("gnn-h1", 1.0), ("gnn-h2", 2.0), ("gnn-h3", 3.0), ("gnn-h4", 4.0)],
        "log": False,
    },
    "epistemic": {
        "axis": "weight of opponent-type information gain",
        "reference": "gnn-h2",
        "points": [
            ("gnn-noepi", 0.0),
            ("gnn-h2", 1.0),
            ("gnn-h2-epi4", 4.0),
            ("gnn-h2-epi16", 16.0),
            ("gnn-h2-epi64", 64.0),
        ],
        "log": True,
    },
    "pragmatic": {
        "axis": "evaluation preference slope (per pawn)",
        "reference": "gnn-h2",
        "points": [
            ("gnn-h2-lam0", 0.0),
            ("gnn-h2", 0.3),
            ("gnn-h2-lam1", 1.0),
            ("gnn-h2-lam3", 3.0),
        ],
        "log": False,
    },
    "sophistication": {
        "axis": "precision over own future choices",
        "reference": "gnn-h3-b2",
        "points": [("gnn-h3b2-gam0", 0.0), ("gnn-h3-b2", 16.0), ("gnn-h3b2-gam64", 64.0)],
        "log": True,
    },
    "belief_anticipation": {
        "axis": "type belief updated inside the plan",
        "reference": "gnn-h4",
        "points": [("gnn-h4-static", 0.0), ("gnn-h4", 1.0)],
        "log": False,
    },
}
#: Anchors each new player meets, by registry group (cheap anchors for cheap players).
ANCHORS_BY_GROUP: dict[str, tuple[str, ...]] = {
    "gnn-grid": ("gnn-h2", "gnn-h3", "gnn-h4"),
    "gnn-sophistication": ("gnn-h2", "gnn-h3", "gnn-h4"),
    "gnn-epistemic": ("typed-tactician", "gnn-h1", "gnn-h2", "gnn-h3"),
    "gnn-pragmatic": ("typed-tactician", "gnn-h1", "gnn-h2", "gnn-h3"),
}
#: The two costliest cells (several seconds per move) meet only the anchors nearest in
#: strength and cost; their contrasts of interest are with h3 and h4.
ANCHORS_BY_PLAYER: dict[str, tuple[str, ...]] = {
    "gnn-h4-b4": ("gnn-h3", "gnn-h4"),
    "gnn-h3-b8": ("gnn-h3", "gnn-h4"),
}
#: Exhaustive shallow configurations included in the pooled compute law.
SHALLOW = ("gnn-h1", "gnn-h2")


def new_players() -> list[str]:
    from gnn_chess.rating.players import PLAYERS

    return [p.name for p in PLAYERS if p.group in ANCHORS_BY_GROUP]


def pairings() -> list[tuple[str, str]]:
    from gnn_chess.rating.players import BY_NAME

    return [
        (n, a)
        for n in new_players()
        for a in ANCHORS_BY_PLAYER.get(n, ANCHORS_BY_GROUP[BY_NAME[n].group])
    ]


def paths(quick: bool) -> tuple[Path, Path]:
    base = ROOT / "output" / "tournament"
    suffix = "_quick" if quick else ""
    return base / f"dimension_games{suffix}.jsonl", base / f"dimension_bootstrap{suffix}.json"


def _r(x: float, digits: int = 1) -> float:
    return round(float(x), digits) + 0.0


def _interval(samples: np.ndarray) -> list[float]:
    low, high = np.percentile(samples, [2.5, 97.5])
    return [_r(low), _r(high)]


def quadratic(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least-squares ``y = a + b x + c x^2``; returns ``(a, b, c)``."""
    design = np.stack([np.ones_like(x), x, x * x], axis=1)
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
    return np.asarray(coef, dtype=np.float64)


def frontier(points: dict[str, tuple[float, float]]) -> list[str]:
    """Names that no other point beats while costing no more (cheapest first)."""
    keep = []
    for name, (cost, elo) in points.items():
        dominated = any(
            other != name and c <= cost and e >= elo and (c < cost or e > elo)
            for other, (c, e) in points.items()
        )
        if not dominated:
            keep.append(name)
    return sorted(keep, key=lambda n: points[n][0])


def _analyse(
    point: dict[str, dict[str, Any]],
    boot: dict[str, np.ndarray],
    compute: dict[str, dict[str, Any]],
) -> Result:
    def cost(name: str) -> float:
        return float(compute[name]["evaluations_per_move"])

    def log_cost(name: str) -> float:
        return math.log10(max(cost(name), 1.0))

    def contrast(hi: str, lo: str) -> dict[str, Any]:
        diff = boot[hi] - boot[lo]
        gain = point[hi]["elo"] - point[lo]["elo"]
        doublings = (log_cost(hi) - log_cost(lo)) / math.log10(2)
        return {
            "from": lo,
            "to": hi,
            "elo_gain": _r(gain),
            "interval": _interval(diff),
            "p_gain_positive": _r(float(np.mean(diff > 0)), 3),
            "cost_ratio": _r(cost(hi) / max(cost(lo), 1.0), 2),
            # Per doubling of cost only where cost changes materially (by at least sqrt 2).
            "elo_per_doubling": _r(gain / doublings) if abs(doublings) >= 0.5 else None,
        }

    from gnn_chess.rating.scaling import fit_scaling

    cells: dict[str, Any] = {}
    for name, horizon, beam in GRID:
        if name in point:
            cells[name] = {
                "horizon": horizon,
                "beam": beam,
                **{k: point[name][k] for k in ("elo", "low", "high", "games")},
                "evaluations_per_move": compute[name]["evaluations_per_move"],
                "seconds_per_move": compute[name]["seconds_per_move"],
            }
    by_cell = {(c["horizon"], c["beam"]): n for n, c in cells.items()}
    depth = [
        contrast(by_cell[(4, b)], by_cell[(3, b)])
        for b in (1, 2, 4)
        if (3, b) in by_cell and (4, b) in by_cell
    ]
    width = [
        contrast(by_cell[(h, 2 * b)], by_cell[(h, b)])
        for h in (3, 4)
        for b in (1, 2, 4)
        if (h, b) in by_cell and (h, 2 * b) in by_cell
    ]
    width_fits = {}
    for h in (3, 4):
        names = [by_cell[key] for key in sorted(by_cell) if key[0] == h]
        if len(names) >= 3:
            width_fits[f"h{h}"] = fit_scaling(
                [log_cost(n) for n in names],
                [point[n]["elo"] for n in names],
                np.array([boot[n] for n in names]).T,
            )
    pooled_names = [n for n in SHALLOW if n in point] + list(cells)
    x = np.array([log_cost(n) for n in pooled_names])
    y = np.array([point[n]["elo"] for n in pooled_names])
    matrix = np.array([boot[n] for n in pooled_names]).T
    w = 1.0 / np.maximum(np.var(matrix, axis=0), 1.0)
    linear = fit_scaling(list(x), list(y), matrix)
    quad_result: dict[str, Any] | None = None
    if len(pooled_names) >= 4:  # three coefficients need at least one residual degree
        quad = quadratic(x, y, w)
        quad_boot = np.array([quadratic(x, row, w) for row in matrix])
        quad_result = {
            "a": _r(quad[0]),
            "b": _r(quad[1]),
            "c": _r(quad[2]),
            "c_interval": _interval(quad_boot[:, 2]),
            "p_c_negative": _r(float(np.mean(quad_boot[:, 2] < 0)), 3),
        }

    sweeps: dict[str, Any] = {}
    for key, sweep in SWEEPS.items():
        members = [(n, v) for n, v in sweep["points"] if n in point]
        ref = sweep["reference"]
        if len(members) < 2 or ref not in point:
            continue
        names = [n for n, _ in members]
        elo_matrix = np.array([boot[n] for n in names]).T
        elos = [point[n]["elo"] for n in names]
        best, worst = int(np.argmax(elos)), int(np.argmin(elos))
        # Best minus worst value, both fixed by their point estimates; the interval is
        # the bootstrap distribution of that one contrast (it can include zero, unlike
        # the bootstrap range, which is biased upward by noise).
        span = boot[names[best]] - boot[names[worst]]
        sweeps[key] = {
            "axis": sweep["axis"],
            "reference": ref,
            "points": [
                {
                    "player": n,
                    "value": v,
                    **{k: point[n][k] for k in ("elo", "low", "high", "games")},
                    "evaluations_per_move": compute[n]["evaluations_per_move"],
                    "vs_reference": contrast(n, ref) if n != ref else None,
                }
                for n, v in members
            ],
            "steps": [contrast(names[i + 1], names[i]) for i in range(len(names) - 1)],
            "best": names[best],
            "best_value": members[best][1],
            "p_best": _r(float(np.mean(np.argmax(elo_matrix, axis=1) == best)), 3),
            "worst": names[worst],
            "worst_value": members[worst][1],
            "range": _r(elos[best] - elos[worst]),
            "range_interval": _interval(span),
            "p_range_positive": _r(float(np.mean(span > 0)), 3),
        }
    sensitivity = sorted(
        (
            {"dimension": k, "range": s["range"], "interval": s["range_interval"]}
            for k, s in sweeps.items()
        ),
        key=lambda d: -float(d["range"]),
    )
    frontier_points = {n: (cost(n), point[n]["elo"]) for n in pooled_names}
    searching = [n for n in point if n.startswith("gnn-") and n in compute and cost(n) > 0]
    global_points = {n: (cost(n), point[n]["elo"]) for n in searching}
    global_frontier = frontier(global_points)
    return {
        "cells": cells,
        "depth_at_fixed_width": depth,
        "width_at_fixed_depth": width,
        "width_fits": width_fits,
        "pooled": {
            "players": pooled_names,
            "linear": linear,
            "elo_per_doubling": _r(linear["slope"] * math.log10(2)),
            "quadratic": quad_result,
        },
        "frontier": frontier(frontier_points),
        "global_frontier": [
            {
                "player": n,
                "elo": point[n]["elo"],
                "low": point[n]["low"],
                "high": point[n]["high"],
                "evaluations_per_move": compute[n]["evaluations_per_move"],
            }
            for n in global_frontier
        ],
        "global_frontier_of": len(searching),
        "sweeps": sweeps,
        "sensitivity": sensitivity,
    }


def play_after(
    specs: list[Any], base: list[dict[str, Any]], games_path: Path, workers: int
) -> tuple[list[dict[str, Any]], float, int]:
    """Play ``specs`` numbered after ``base``'s games; ``(records, wall seconds, resumed)``.

    Each finished game is appended to ``games_path`` with suffix ``.partial.jsonl``
    and a relaunched run resumes from it; if ``games_path`` already exists
    (re-analysis), its games are loaded, not replayed.
    """
    from gnn_chess.rating.tournament import GameSpec, read_jsonl, write_jsonl
    from gnn_chess.rating.tournament import run as run_games

    offset = 1 + max((int(r["index"]) for r in base), default=-1)
    specs = [
        GameSpec(s.index + offset, s.white, s.black, s.opening, s.seed, s.ply_cap) for s in specs
    ]
    checkpoint = games_path.with_suffix(".partial.jsonl")
    if games_path.exists() and not checkpoint.exists():
        # Re-analysis: games already played are loaded, not replayed.
        checkpoint.write_bytes(games_path.read_bytes())
    resumed = len(read_jsonl(checkpoint)) if checkpoint.exists() else 0
    start = time.perf_counter()
    records = run_games(specs, workers=workers, checkpoint=checkpoint)
    wall = time.perf_counter() - start
    write_jsonl(records, games_path)
    checkpoint.unlink()
    return records, wall, resumed


def fit_joint(
    joint: list[dict[str, Any]], samples: int, boot_path: Path
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, np.ndarray], dict[str, Any]]:
    """Bradley-Terry fit of ``joint`` anchored at random = 0 with stratified bootstrap.

    Writes the replicates to ``boot_path``; returns the summary (without the
    replicates), point ratings by player, replicates by player and per-player compute.
    """
    from gnn_chess.experiments.e12_tournament import per_player_compute, players_in
    from gnn_chess.rating import elo

    players = players_in(joint)
    summary = elo.summarise(joint, players, anchor="random", samples=samples)
    boot_raw = summary.pop("bootstrap_elo")
    boot_path.write_text(json.dumps(boot_raw, sort_keys=True) + "\n", encoding="utf-8")
    point = {r["player"]: r for r in summary["ratings"]}
    boot = {p: np.asarray(boot_raw[p], dtype=np.float64) for p in players}
    return summary, point, boot, per_player_compute(joint)


def run(quick: bool) -> Result:
    from gnn_chess.experiments.e12_tournament import paths as e12_paths
    from gnn_chess.rating.tournament import read_jsonl, schedule

    e12_games, _ = e12_paths(quick)
    if not e12_games.exists():
        raise RuntimeError(f"E14 needs E12's games ({e12_games}); run E12 first")
    base = read_jsonl(e12_games)
    if quick:
        pairs = [("gnn-h2-epi16", "gnn-h2"), ("gnn-h2-lam1", "gnn-h1")]
        specs = schedule(pairs, opening_indices=[0], ply_cap=12)
        workers, samples = 2, 50
    else:
        pairs = pairings()
        specs = schedule(pairs)
        workers, samples = 4, 1000
    games_path, boot_path = paths(quick)
    records, wall, resumed = play_after(specs, base, games_path, workers)
    joint = base + records
    summary, point, boot, compute = fit_joint(joint, samples, boot_path)
    players = list(boot)
    return {
        "protocol": {
            "new_players": new_players() if not quick else sorted({a for a, _ in pairs}),
            "anchors_by_group": {k: list(v) for k, v in ANCHORS_BY_GROUP.items()},
            "anchors_by_player": {k: list(v) for k, v in ANCHORS_BY_PLAYER.items()},
            "pairings": len(pairs),
            "games": len(records),
            "joint_games": len(joint),
            "ply_cap": specs[0].ply_cap,
            "workers": workers,
            "bootstrap_samples": samples,
        },
        "wall_seconds": round(wall, 1),
        "resumed_games": resumed,
        "adjudicated_games": sum(1 for r in records if r["adjudicated"]),
        "games_file": str(games_path.relative_to(ROOT)),
        "bootstrap_file": str(boot_path.relative_to(ROOT)),
        "joint_ratings": summary["ratings"],
        "compute": {p: compute[p] for p in players},
        **_analyse(point, boot, compute),
    }


def render(result: Result) -> list[str]:
    p = result["protocol"]
    lines = [
        f"{p['games']} new games over {p['pairings']} pairings, fitted jointly with E12 "
        f"({p['joint_games']} games); anchor random = 0, {p['bootstrap_samples']} stratified "
        f"bootstrap replicates; {result['adjudicated_games']} new games adjudicated.",
    ]
    for key, s in result["sweeps"].items():
        lines += [
            "",
            f"**{key.replace('_', ' ').capitalize()}** ({s['axis']}; reference {s['reference']}):",
            "",
        ]
        rows = []
        for q in s["points"]:
            c = q["vs_reference"]
            rows.append(
                [
                    q["player"],
                    f"{q['value']:g}",
                    q["elo"],
                    f"{q['low']}–{q['high']}",
                    q["evaluations_per_move"],
                    "—"
                    if c is None
                    else f"{c['elo_gain']} [{c['interval'][0]}, {c['interval'][1]}]",
                    "—" if c is None else c["p_gain_positive"],
                ]
            )
        lines += table(
            [
                "Player",
                "Value",
                "Elo",
                "95% interval",
                "Positions / move",
                "vs reference",
                "P(better)",
            ],
            rows,
            "lrrrrrr",
        )
        lines += [
            "",
            "Adjacent steps: "
            + "; ".join(
                f"{c['from']} → {c['to']} {c['elo_gain']} [{c['interval'][0]}, {c['interval'][1]}]"
                + (
                    f" ({c['elo_per_doubling']} per doubling of cost)"
                    if c["elo_per_doubling"] is not None
                    else ""
                )
                for c in s["steps"]
            )
            + ".",
            "",
            f"Best: {s['best']} (value {s['best_value']:g}, best in {s['p_best']} of replicates); "
            f"best minus worst ({s['worst']}, value {s['worst_value']:g}): {s['range']} Elo "
            f"[{s['range_interval'][0]}, {s['range_interval'][1]}], "
            f"P(> 0) {s['p_range_positive']}.",
        ]
    if result["cells"]:
        rows = [
            [
                n,
                c["horizon"],
                f"{c['beam']}/{c['beam']}",
                c["elo"],
                f"{c['low']}–{c['high']}",
                c["evaluations_per_move"],
                c["seconds_per_move"],
            ]
            for n, c in sorted(
                result["cells"].items(), key=lambda kv: (kv[1]["horizon"], kv[1]["beam"])
            )
        ]
        lines += ["", "**Depth and width grid:**", ""]
        lines += table(
            [
                "Cell",
                "Horizon",
                "Beams",
                "Elo",
                "95% interval",
                "Positions / move",
                "Seconds / move",
            ],
            rows,
            "lrrrrrr",
        )
        for title, key in (
            ("One more ply at equal beams", "depth_at_fixed_width"),
            ("Doubled beams at equal horizon", "width_at_fixed_depth"),
        ):
            if result[key]:
                lines += ["", f"{title}:", ""]
                lines += table(
                    [
                        "From",
                        "To",
                        "Elo gain",
                        "95% interval",
                        "P(gain > 0)",
                        "Cost ratio",
                        "Elo per doubling",
                    ],
                    [
                        [
                            c["from"],
                            c["to"],
                            c["elo_gain"],
                            f"{c['interval'][0]}–{c['interval'][1]}",
                            c["p_gain_positive"],
                            c["cost_ratio"],
                            c["elo_per_doubling"],
                        ]
                        for c in result[key]
                    ],
                    "llrrrrr",
                )
    pooled = result["pooled"]
    lin, quad = pooled["linear"], pooled["quadratic"]
    law = (
        f"Pooled over {', '.join(pooled['players'])}: Elo = {lin['intercept']} + {lin['slope']} "
        f"log10(positions/move), slope interval [{lin['slope_low']}, {lin['slope_high']}] "
        f"({pooled['elo_per_doubling']} per doubling)."
    )
    if quad is not None:
        law += (
            f" Quadratic term {quad['c']} [{quad['c_interval'][0]}, {quad['c_interval'][1]}], "
            f"P(negative) {quad['p_c_negative']}."
        )
    lines += [
        "",
        law + f" Elo-cost frontier of the depth and width grid: {', '.join(result['frontier'])}.",
        "",
        f"Elo-cost frontier over all {result['global_frontier_of']} searching GNN configurations "
        "(cheapest first): "
        + ", ".join(
            f"{f['player']} ({f['elo']} at {f['evaluations_per_move']} positions/move)"
            for f in result["global_frontier"]
        )
        + ".",
        "",
        "Sensitivity (best minus worst value of each dimension, Elo): "
        + "; ".join(
            f"{d['dimension']} {d['range']} [{d['interval'][0]}, {d['interval'][1]}]"
            for d in result["sensitivity"]
        )
        + ".",
    ]
    return lines


EXPERIMENT = Experiment("E14", "Strength across generative-model dimensions", run, render, order=14)
