"""E13: scaling of internal Elo with compute, from E12's game records.

Fits ``Elo = a + b log10(positions evaluated per move)`` (and per second of
wall time, and per ply of horizon) across the GNN depth family and across all
GNN configurations, by weighted least squares with bootstrap slope intervals,
and reports the marginal gain of each extra ply with paired bootstrap
intervals and the direct head-to-head score.
Requires E12 to have been run in the same mode.
"""

from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path

import numpy as np

from gnn_chess.experiments import Experiment, Result, table

ROOT = Path(__file__).resolve().parents[3]


def _beam_model(per_move: dict[str, float]) -> dict[str, float]:
    """Analytic positions-per-move for the beam recursion from measured h1 and h2 costs.

    N1 = b, N2 = b b', N3 = b (b' + R (b' + B)), N4 = b (b' + R (b' + B b')),
    with b = N1 measured, b' = N2 / N1, and the declared beams (R, B).
    """
    b = per_move["gnn-h1"]
    b2 = per_move["gnn-h2"] / b
    out = {"gnn-h1": b, "gnn-h2": b * b2}
    out["gnn-h3"] = b * (b2 + 4 * (b2 + 4))
    out["gnn-h4"] = b * (b2 + 2 * (b2 + 2 * b2))
    return {k: round(v, 1) for k, v in out.items()}


def _head_to_head(records: list[dict[str, object]], names: list[str]) -> list[Result]:
    """Observed score of each depth-family player against the next shallower one."""
    out: list[Result] = []
    for lower, upper in pairwise(names):
        games, score = 0, 0.0
        for r in records:
            white_score = float(r["white_score"])  # type: ignore[arg-type]
            if (r["white"], r["black"]) == (upper, lower):
                games, score = games + 1, score + white_score
            elif (r["white"], r["black"]) == (lower, upper):
                games, score = games + 1, score + 1.0 - white_score
        out.append({"player": upper, "opponent": lower, "games": games, "score": score})
    return out


def run(quick: bool) -> Result:
    from gnn_chess.experiments.e12_tournament import paths, per_player_compute
    from gnn_chess.rating.players import BY_NAME, DEPTH_FAMILY
    from gnn_chess.rating.scaling import fit_scaling, marginal_steps
    from gnn_chess.rating.tournament import read_jsonl

    games_path, boot_path = paths(quick)
    records = read_jsonl(games_path)
    boot = json.loads(boot_path.read_text(encoding="utf-8"))
    compute = per_player_compute(records)
    from gnn_chess.rating import elo

    players = [p for p in BY_NAME if p in boot]
    point = elo.fit(records, players, anchor="random").as_dict()
    gnn = [p for p in players if p.startswith("gnn-")]
    depth = [p for p in DEPTH_FAMILY if p in players]
    result: Result = {"players": {}}
    for name in gnn:
        result["players"][name] = {
            "elo": round(point[name], 1),
            "evaluations_per_move": compute[name]["evaluations_per_move"],
            "seconds_per_move": compute[name]["seconds_per_move"],
            "horizon": BY_NAME[name].horizon,
        }

    def fit(names: list[str], key: str, transform: bool = True) -> Result:
        xs = [
            math.log10(max(float(result["players"][n][key]), 1e-9))
            if transform
            else float(result["players"][n][key])
            for n in names
        ]
        matrix = np.array([boot[n] for n in names]).T
        return fit_scaling(xs, [point[n] for n in names], matrix)

    if len(depth) >= 2:
        f_eval = fit(depth, "evaluations_per_move")
        f_time = fit(depth, "seconds_per_move")
        f_ply = fit(depth, "horizon", transform=False)
        result["depth_family"] = {
            "players": depth,
            "elo_vs_log10_evaluations": f_eval,
            "elo_per_doubling_evaluations": round(f_eval["slope"] * math.log10(2), 1) + 0.0,
            "elo_per_doubling_interval": [
                round(f_eval["slope_low"] * math.log10(2), 1),
                round(f_eval["slope_high"] * math.log10(2), 1),
            ],
            "elo_vs_log10_seconds": f_time,
            "elo_per_ply": f_ply,
            "steps": marginal_steps(
                depth, point, boot, {n: compute[n]["evaluations_per_move"] for n in depth}
            ),
            "head_to_head": _head_to_head(records, depth),
        }
    if len(gnn) >= 3:
        f_all = fit(gnn, "evaluations_per_move")
        result["all_gnn"] = {
            "players": gnn,
            "elo_vs_log10_evaluations": f_all,
            "elo_per_doubling_evaluations": round(f_all["slope"] * math.log10(2), 1) + 0.0,
        }
    if all(n in compute for n in ("gnn-h1", "gnn-h2")) and len(depth) == 4:
        measured = {n: compute[n]["evaluations_per_move"] for n in depth}
        result["beam_model"] = {"measured": measured, "predicted": _beam_model(measured)}
    return result


def render(result: Result) -> list[str]:
    rows = [
        [
            n,
            p["horizon"] if p["horizon"] is not None else "—",
            p["elo"],
            p["evaluations_per_move"],
            p["seconds_per_move"],
        ]
        for n, p in result["players"].items()
    ]
    lines = table(
        ["GNN player", "Horizon", "Elo", "Positions evaluated / move", "Seconds / move"],
        rows,
        "lrrrr",
    )
    d = result.get("depth_family")
    if d:
        e, t, p = d["elo_vs_log10_evaluations"], d["elo_vs_log10_seconds"], d["elo_per_ply"]
        lines += [
            "",
            f"Depth family ({', '.join(d['players'])}): Elo = {e['intercept']} + {e['slope']} "
            f"log10(positions/move), slope 95% interval [{e['slope_low']}, {e['slope_high']}]; "
            f"{d['elo_per_doubling_evaluations']} Elo per doubling of positions evaluated "
            f"(interval {d['elo_per_doubling_interval']}). Against wall time: slope "
            f"{t['slope']} [{t['slope_low']}, {t['slope_high']}] per decade. Per ply of "
            f"horizon: {p['slope']} [{p['slope_low']}, {p['slope_high']}].",
        ]
    if d and d.get("steps"):
        h2h = {(h["player"], h["opponent"]): h for h in d.get("head_to_head", [])}
        rows = []
        for step in d["steps"]:
            h = h2h.get((step["to"], step["from"]))
            per = step.get("gain_per_doubling", "—")
            interval = step.get("gain_per_doubling_interval")
            rows.append(
                [
                    f"{step['from']} → {step['to']}",
                    step["gain"],
                    f"[{step['gain_low']}, {step['gain_high']}]",
                    step["p_gain_positive"],
                    step["cost_ratio"],
                    f"{per} [{interval[0]}, {interval[1]}]" if interval else per,
                    step.get("p_smaller_than_first_step", "—"),
                    f"{h['score']} / {h['games']}" if h else "—",
                ]
            )
        lines += [
            "",
            "Marginal gain of each extra ply (paired bootstrap differences; the last column "
            "is the deeper player's own score in their direct games):",
            "",
            *table(
                [
                    "Step",
                    "Elo gain",
                    "95% interval",
                    "P(gain > 0)",
                    "Cost ratio",
                    "Elo per doubling [95%]",
                    "P(smaller per doubling than first step)",
                    "Head-to-head",
                ],
                rows,
                "lrlrrlrr",
            ),
        ]
    a = result.get("all_gnn")
    if a:
        f = a["elo_vs_log10_evaluations"]
        lines += [
            "",
            f"All GNN configurations: slope {f['slope']} [{f['slope_low']}, {f['slope_high']}] "
            f"per decade of positions evaluated ({a['elo_per_doubling_evaluations']} per "
            f"doubling); weighted RMSE {f['weighted_rmse']} Elo.",
        ]
    if d:
        lines += [
            "",
            "For orientation only: self-play experiments with full-width alpha-beta programs "
            "reported roughly 200-250 rating points per extra ply at depths of about 3-8 "
            "plies (Thompson, 1982); diminishing returns at greater depths were later found "
            "with 95% confidence (Heinz, 2001). The depth family here plans 1-4 plies with "
            "narrowing beams and a few declared features, so only the form of the relation "
            "is comparable; see docs/ratings.md.",
        ]
    m = result.get("beam_model")
    if m:
        lines += [
            "",
            *table(
                ["Player", "Measured positions / move", "Beam model"],
                [[k, m["measured"][k], m["predicted"][k]] for k in m["measured"]],
                "lrr",
            ),
        ]
    return lines


EXPERIMENT = Experiment("E13", "Scaling of internal Elo with compute", run, render, order=13)
