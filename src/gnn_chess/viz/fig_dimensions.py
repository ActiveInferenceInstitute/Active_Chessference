"""Strength across generative-model dimensions (E14).

Five figures read the receipt (``output/results.json``): one panel per swept
dimension, the depth x width grid on the cost plane, every configuration on
the Elo-cost frontier, the depth and width contrasts, and the sensitivity of
internal Elo to each dimension. Ratings are internal to the tournament pool
(random mover = 0), not FIDE Elo.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import numpy as np

from gnn_chess.viz import style
from gnn_chess.viz.figures import Figure

HORIZON_COLOURS = style.HORIZON_COLOURS
DIMENSION_COLOURS = style.DIMENSION_COLOURS
DIMENSION_TITLES = {
    "depth": "Planning depth",
    "epistemic": "Epistemic weight",
    "pragmatic": "Evaluation preference",
    "sophistication": "Future-choice precision",
    "belief_anticipation": "Anticipated belief updates",
}
#: Two-line titles for the narrow sweep panels.
SWEEP_TITLES = {
    "depth": "Planning\ndepth",
    "epistemic": "Epistemic\nweight",
    "pragmatic": "Evaluation\npreference",
    "sophistication": "Future-choice\nprecision",
    "belief_anticipation": "Anticipated\nbelief updates",
}
DECLARED = {"depth": 2.0, "epistemic": 1.0, "pragmatic": 0.3, "sophistication": 16.0}
#: Depth (one more ply) and width (doubled beams), as in the rating groups.
DEPTH, WIDTH = style.GROUP_COLOURS["gnn-depth"], style.GROUP_COLOURS["gnn-grid"]


def _e14(results: dict[str, Any]) -> dict[str, Any] | None:
    entry = results.get("experiments", {}).get("E14")
    return None if entry is None else dict(entry["result"])


def _interval_handles(declared: bool = False) -> list[Any]:
    handles = [style.handle(style.GREY, "point estimate with 95% bootstrap interval")]
    if declared:
        handles.append(
            style.handle(
                style.GREY, "declared value", ls="none", mfc="white", mec=style.GREY, mew=1.1
            )
        )
    return handles


def _sweeps(results: dict[str, Any], out: Path) -> list[Path]:
    e14 = _e14(results)
    if e14 is None or not e14.get("sweeps"):
        return []
    keys = [k for k in DIMENSION_TITLES if k in e14["sweeps"]]
    # One shared Elo axis, so the size of each dimension's effect compares at a glance.
    fig, axes = style.subplots(1, len(keys), height=2.85, squeeze=False, sharey=True)
    for k, (ax, key) in enumerate(zip(axes.flat, keys, strict=False)):
        sweep = e14["sweeps"][key]
        colour = DIMENSION_COLOURS[key]
        pts = sweep["points"]
        if key == "belief_anticipation":
            xs = np.arange(len(pts), dtype=float)
            ax.set_xticks(xs, ["held\nfixed" if p["value"] == 0 else "updated" for p in pts])
            ax.set_xlim(-0.6, len(pts) - 0.4)
        else:
            values = np.array([p["value"] for p in pts], dtype=float)
            if key in ("epistemic", "pragmatic", "sophistication"):
                # Log axis for geometric sweeps; 0 is drawn one sweep step left of the
                # smallest positive value and labelled as 0.
                positive = np.sort(values[values > 0])
                step = positive[1] / positive[0] if positive.size > 1 else 4.0
                floor = positive.min() / step if positive.size else 1.0
                xs = np.where(values > 0, values, floor)
                ax.set_xscale("log")
                ax.set_xticks(xs, [f"{v:g}" for v in values])
                ax.minorticks_off()
                ax.set_xlim(xs.min() / step**0.45, xs.max() * step**0.45)
            else:
                xs = values
                ax.set_xticks(xs, [f"{v:g}" for v in values])
                pad = 0.08 * (xs.max() - xs.min())
                ax.set_xlim(xs.min() - pad, xs.max() + pad)
        elo = np.array([p["elo"] for p in pts])
        ax.plot(xs, elo, "-", color=colour, lw=0.9, alpha=0.5, zorder=2)
        for x, p in zip(xs, pts, strict=True):
            style.point_interval(
                ax,
                float(x),
                p["elo"],
                p["low"],
                p["high"],
                colour,
                filled=p["player"] != sweep["reference"],
                size=4.5,
            )
        style.panel(ax, "abcdefgh"[k], SWEEP_TITLES.get(key, DIMENSION_TITLES[key]))
        ax.set_xlabel("\n".join(textwrap.wrap(sweep["axis"], 16)), fontsize=style.LABEL_SIZE)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        style.grid(ax, "y")
    axes[0, 0].set_ylabel("internal Elo (random = 0)")
    fig.legend(handles=_interval_handles(declared=True), loc="outside upper center", ncol=2)
    return [style.save(fig, out, "dimension_sweeps")]


def _sensitivity(results: dict[str, Any], out: Path) -> list[Path]:
    e14 = _e14(results)
    if e14 is None or not e14.get("sensitivity"):
        return []
    rows = e14["sensitivity"][::-1]
    fig, ax = style.subplots(height=0.28 * len(rows) + 0.8)
    for y, d in enumerate(rows):
        colour = DIMENSION_COLOURS.get(d["dimension"], style.GREY)
        ax.barh(y, d["range"], color=style.tint(colour, 0.65), height=0.62, linewidth=0)
        style.point_interval(
            ax,
            d["range"],
            y,
            d["interval"][0],
            d["interval"][1],
            colour,
            horizontal=True,
            linewidth=1.4,
            size=5,
        )
        ax.annotate(
            f"{d['range']:.0f}",
            (max(d["interval"][1], d["range"]), y),
            textcoords="offset points",
            xytext=(5, 0),
            va="center",
            fontsize=style.LABEL_SIZE,
        )
    ax.set_yticks(
        range(len(rows)), [DIMENSION_TITLES.get(d["dimension"], d["dimension"]) for d in rows]
    )
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.axvline(0, color="#555555", lw=0.6)
    ax.set_xlabel("Elo difference, best minus worst swept value")
    lo = min(0.0, min(d["interval"][0] for d in rows))
    ax.set_xlim(lo * 1.1 - 10, max(d["interval"][1] for d in rows) * 1.1 + 10)
    style.grid(ax, "x")
    handles = [
        style.handle(style.GREY, "point estimate (bar and dot) with 95% bootstrap interval"),
    ]
    fig.legend(handles=handles, loc="outside upper center")
    return [style.save(fig, out, "dimension_sensitivity")]


def _cost_plane(results: dict[str, Any], out: Path) -> list[Path]:
    e14 = _e14(results)
    if e14 is None or not e14.get("cells"):
        return []
    ratings = {r["player"]: r for r in e14["joint_ratings"]}
    compute = e14["compute"]
    cells = e14["cells"]
    fig, ax = style.subplots(height=3.0)
    pooled = e14["pooled"]
    xs = [np.log10(compute[n]["evaluations_per_move"]) for n in pooled["players"]]
    grid = np.linspace(min(xs) - 0.1, max(xs) + 0.1, 80)
    q = pooled["quadratic"]
    if q is not None:
        ax.plot(
            10**grid,
            q["a"] + q["b"] * grid + q["c"] * grid**2,
            color=style.MODEL,
            lw=0.8,
            ls=(0, (4, 2)),
            label="pooled quadratic in log cost",
            zorder=1,
        )
    by_cell = {(c["horizon"], c["beam"]): c for c in cells.values()}
    for beam in (1, 2, 4):
        if (3, beam) in by_cell and (4, beam) in by_cell:
            a, b = by_cell[(3, beam)], by_cell[(4, beam)]
            ax.plot(
                [a["evaluations_per_move"], b["evaluations_per_move"]],
                [a["elo"], b["elo"]],
                ":",
                color=style.GREY,
                lw=1.0,
                zorder=1,
            )
    ax.plot([], [], ":", color=style.GREY, lw=1.0, label="+1 ply at equal beams")
    for name, horizon in (("gnn-h1", 1), ("gnn-h2", 2)):
        if name in ratings and name in compute:
            r, x = ratings[name], compute[name]["evaluations_per_move"]
            style.point_interval(
                ax,
                x,
                r["elo"],
                r["low"],
                r["high"],
                HORIZON_COLOURS[horizon],
                label=f"horizon {horizon}",
            )
            ax.annotate(
                f"h{horizon}",
                (x, r["elo"]),
                textcoords="offset points",
                xytext=(5, -9),
                fontsize=style.LABEL_SIZE,
                color=style.INK,
            )
    markers = {3: "o", 4: "s"}
    for horizon in (3, 4):
        row = sorted((b, c) for (h, b), c in by_cell.items() if h == horizon)
        if not row:
            continue
        colour = HORIZON_COLOURS[horizon]
        ax.plot(
            [c["evaluations_per_move"] for _, c in row],
            [c["elo"] for _, c in row],
            "-",
            color=colour,
            lw=1.1,
            zorder=2,
        )
        for j, (beam, c) in enumerate(row):
            style.point_interval(
                ax,
                c["evaluations_per_move"],
                c["elo"],
                c["low"],
                c["high"],
                colour,
                marker=markers[horizon],
                label=f"horizon {horizon}, widening beams" if j == 0 else None,
            )
            # Beam labels sit beyond the interval ends: above for horizon 3, below for 4.
            above = horizon == 3
            ax.annotate(
                f"{beam}/{beam}",
                (c["evaluations_per_move"], c["high"] if above else c["low"]),
                textcoords="offset points",
                xytext=(0, 2 if above else -2),
                ha="center",
                va="bottom" if above else "top",
                fontsize=style.LABEL_SIZE,
                bbox={"boxstyle": "square,pad=0.1", "facecolor": "white", "edgecolor": "none"},
                color=colour,
                fontweight="bold",
            )
    fx = [compute[n]["evaluations_per_move"] for n in e14["frontier"]]
    fy = [ratings[n]["elo"] for n in e14["frontier"]]
    ax.plot(
        fx,
        fy,
        "o",
        ms=10,
        mfc="none",
        mec=style.INK,
        mew=0.8,
        label="Elo-cost frontier",
        zorder=4,
    )
    ax.set_xscale("log")
    ax.set_xlabel("positions evaluated per agent move (log scale)")
    ax.set_ylabel("internal Elo (random = 0)")
    style.grid(ax, "both")
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(
        range(len(labels)), key=lambda i: (not labels[i].startswith("horizon"), labels[i])
    )
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
    )
    ax.text(
        1.02,
        0.08,
        "point labels: beams\n(agent / reply)",
        transform=ax.transAxes,
        fontsize=style.LABEL_SIZE,
        color="#555555",
        va="bottom",
    )
    return [style.save(fig, out, "grid_cost_plane")]


def _contrasts(results: dict[str, Any], out: Path) -> list[Path]:
    e14 = _e14(results)
    if e14 is None:
        return []
    rows = [("depth", c) for c in e14["depth_at_fixed_width"]] + [
        ("width", c) for c in e14["width_at_fixed_depth"]
    ]
    if not rows:
        return []
    fig, ax = style.subplots(height=0.2 * len(rows) + 0.85)
    ordered = rows[::-1]
    for y, (kind, c) in enumerate(ordered):
        colour = DEPTH if kind == "depth" else WIDTH
        style.point_interval(
            ax,
            c["elo_gain"],
            y,
            c["interval"][0],
            c["interval"][1],
            colour,
            horizontal=True,
            linewidth=1.8,
            size=5,
        )
        ax.annotate(
            f"cost ×{c['cost_ratio']:g}",
            (max(c["interval"][1], c["elo_gain"]), y),
            textcoords="offset points",
            xytext=(5, 0),
            va="center",
            fontsize=style.LABEL_SIZE,
            color="#444444",
        )
    kinds = [k for k, _ in ordered]
    for y in range(1, len(kinds)):
        if kinds[y] != kinds[y - 1]:
            ax.axhline(y - 0.5, color=style.LIGHT_GREY, lw=0.8)
    ax.set_yticks(range(len(rows)), [f"{c['from']} → {c['to']}" for _, c in ordered])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.axvline(0, color="#555555", lw=0.6)
    ax.set_xlabel("Elo gain from the change (95% bootstrap interval)")
    lo = min(c["interval"][0] for _, c in rows)
    hi = max(c["interval"][1] for _, c in rows)
    span = max(hi - lo, 100.0)
    ax.set_xlim(lo - 0.05 * span, hi + 0.2 * span)
    style.grid(ax, "x")
    handles = [
        style.handle(DEPTH, "one more ply at equal beams (depth)", lw=1.8),
        style.handle(WIDTH, "doubled beams at equal horizon (width)", lw=1.8),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
    return [style.save(fig, out, "grid_contrasts")]


def _frontier(results: dict[str, Any], out: Path) -> list[Path]:
    from gnn_chess.rating.players import BY_NAME

    e14 = _e14(results)
    if e14 is None or not e14.get("global_frontier"):
        return []
    compute = e14["compute"]
    ratings = {r["player"]: r for r in e14["joint_ratings"]}
    names = [
        n
        for n in ratings
        if n.startswith("gnn-") and float(compute.get(n, {}).get("evaluations_per_move", 0)) > 0
    ]
    on = {f["player"] for f in e14["global_frontier"]}
    frontier = sorted(e14["global_frontier"], key=lambda f: f["evaluations_per_move"])
    fig, ax = style.subplots(height=3.0)
    fx = [f["evaluations_per_move"] for f in frontier]
    fy = [f["elo"] for f in frontier]
    ax.step(fx, fy, where="post", color=style.INK, lw=0.9, label="Elo-cost frontier", zorder=2)
    groups: set[str] = set()
    for n in sorted(names, key=lambda n: n in on):
        group = BY_NAME[n].group
        groups.add(group)
        colour = style.GROUP_COLOURS.get(group, style.GREY)
        r, x = ratings[n], compute[n]["evaluations_per_move"]
        style.point_interval(
            ax,
            x,
            r["elo"],
            r["low"],
            r["high"],
            colour,
            size=5.5 if n in on else 3.5,
            linewidth=1.0 if n in on else 0.6,
            alpha=1.0 if n in on else 0.55,
            zorder=4 if n in on else 3,
        )
    last = len(frontier) - 1
    for k, f in enumerate(frontier):
        right = k in (0, last)
        ax.annotate(
            f["player"].replace("gnn-", ""),
            (f["evaluations_per_move"], f["elo"]),
            textcoords="offset points",
            xytext=((6, 6) if k == 0 else (6, -2)) if right else (-6, 3),
            ha="left" if right else "right",
            va="center",
            fontsize=style.LABEL_SIZE,
            fontweight="bold",
            color=style.INK,
            zorder=5,
        )
    ax.set_xscale("log")
    ax.set_xlabel("positions evaluated per agent move (log scale)")
    ax.set_ylabel("internal Elo (random = 0)")
    style.grid(ax, "both")
    handles = [style.handle(style.INK, "Elo-cost frontier", marker="", lw=0.9)]
    handles += [
        style.handle(style.GROUP_COLOURS[g], style.GROUP_LABELS.get(g, g))
        for g in style.GROUP_COLOURS
        if g in groups
    ]
    handles.append(style.handle(style.GREY, "labelled, large: on the frontier", ls="none", ms=5.5))
    ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        title=f"{e14['global_frontier_of']} GNN configurations",
        alignment="left",
    )
    return [style.save(fig, out, "efficiency_frontier")]


FIGURES = (
    Figure(
        "dimension_sweeps",
        "Internal Elo along each swept model dimension with the declared value marked (E14).",
        _sweeps,
    ),
    Figure(
        "dimension_sensitivity",
        "Elo difference between the best and worst swept value of each model dimension, "
        "with bootstrap intervals (E14).",
        _sensitivity,
    ),
    Figure(
        "grid_cost_plane",
        "Internal Elo against positions evaluated per move for the horizon x beam grid, "
        "with the frontier and the pooled fit (E14).",
        _cost_plane,
    ),
    Figure(
        "efficiency_frontier",
        "Every searching GNN configuration on the Elo-cost plane, with the frontier of those "
        "no other beats at equal or lower cost (E14).",
        _frontier,
    ),
    Figure(
        "grid_contrasts",
        "Elo gained by one more ply at equal beams and by doubled beams at equal horizon (E14).",
        _contrasts,
    ),
)
