"""Rating and adjudication figures (E12, E13).

All read the receipt (``output/results.json``) and, for the scaling band,
the bootstrap ratings E12 wrote beside its game records. Ratings are internal
to the tournament pool, not FIDE Elo; the captions say so.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from gnn_chess.viz import style
from gnn_chess.viz.figures import Figure

ROOT = Path(__file__).resolve().parents[3]
DEPTH_LABEL_OFFSETS = {
    "gnn-h1": (6, -10),
    "gnn-h2": (-14, 6),
    "gnn-h3": (-15, -10),
    "gnn-h4": (5, 5),
}
#: Group colours live in :mod:`gnn_chess.viz.style`; kept here for importers.
GROUP_COLOURS = style.GROUP_COLOURS
#: Planning-horizon beams of the depth family beyond two plies (E13 protocol).
DEPTH_BEAMS = {3: "4/4", 4: "2/2"}


def _e12(results: dict[str, Any]) -> dict[str, Any] | None:
    entry = results.get("experiments", {}).get("E12")
    return None if entry is None else dict(entry["result"])


def _e13(results: dict[str, Any]) -> dict[str, Any] | None:
    entry = results.get("experiments", {}).get("E13")
    return None if entry is None else dict(entry["result"])


def group_handles(groups: list[str], **kwargs: Any) -> list[Any]:
    """Legend handles (marker and interval line) for rating-pool groups, in house order."""
    return [
        style.handle(GROUP_COLOURS[g], style.GROUP_LABELS.get(g, g), **kwargs)
        for g in GROUP_COLOURS
        if g in groups
    ]


def _ladder(results: dict[str, Any], out: Path) -> list[Path]:
    from gnn_chess.rating.players import BY_NAME

    e12 = _e12(results)
    if e12 is None:
        return []
    rows = e12["ratings"][::-1]
    fig, ax = style.subplots(height=0.22 * len(rows) + 1.0)
    for y, r in enumerate(rows):
        colour = GROUP_COLOURS[BY_NAME[r["player"]].group]
        style.point_interval(
            ax, r["elo"], y, r["low"], r["high"], colour, horizontal=True, linewidth=1.6, size=5
        )
        ax.annotate(
            f"{r['elo']:.0f}",
            (r["high"], y),
            textcoords="offset points",
            xytext=(4, 0),
            va="center",
            fontsize=style.LABEL_SIZE,
        )
    ax.set_yticks(range(len(rows)), [r["player"] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.axvline(0, color=style.GREY, lw=0.6, ls=":")
    lows, highs = [r["low"] for r in rows], [r["high"] for r in rows]
    span = max(max(highs) - min(lows), 100.0)
    ax.set_xlim(min(lows) - 0.04 * span, max(highs) + 0.08 * span)
    ax.set_xlabel("internal Elo (random mover = 0); lines: 95% bootstrap intervals")
    style.grid(ax, "x")
    ax.text(
        0.99,
        0.03,
        f"{e12['protocol']['games']} games, {len(rows)} players",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=style.LABEL_SIZE,
        color="#555555",
    )
    present = sorted({BY_NAME[r["player"]].group for r in rows})
    fig.legend(handles=group_handles(present), loc="outside upper center", ncol=3)
    return [style.save(fig, out, "elo_ladder")]


def _adjudication_sensitivity(results: dict[str, Any], out: Path) -> list[Path]:
    e12 = _e12(results)
    if e12 is None or not e12.get("sensitivity"):
        return []
    rows = e12["ratings"][::-1]
    sensitivity = e12["sensitivity"]
    scenarios = (
        ("Material adjudication", style.AGENT, "o", [r["elo"] for r in rows]),
        (
            "Adjudicated scored as draws",
            style.TEAL,
            "s",
            [sensitivity["adjudicated_as_draws"][r["player"]] for r in rows],
        ),
        (
            "Adjudicated omitted",
            style.WINE,
            "D",
            [sensitivity["without_adjudicated"][r["player"]] for r in rows],
        ),
    )
    positions = np.arange(len(rows))
    values_by_player = list(zip(*(s[3] for s in scenarios), strict=True))
    fig, ax = style.subplots(height=0.22 * len(rows) + 1.05)
    ax.hlines(
        positions,
        [min(values) for values in values_by_player],
        [max(values) for values in values_by_player],
        color=style.LIGHT_GREY,
        lw=0.9,
        zorder=2,
    )
    for (label, colour, marker, estimates), offset in zip(
        scenarios, (0.0, -0.14, 0.14), strict=True
    ):
        ax.plot(
            estimates,
            positions + offset,
            linestyle="none",
            marker=marker,
            color=colour,
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=0.45,
            label=label,
            zorder=3,
        )
    ax.set_yticks(positions, [r["player"] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.axvline(0, color=style.GREY, lw=0.7, ls=":")
    ax.set_xlabel("Internal Elo (random mover = 0)")
    style.grid(ax, "x")
    fig.legend(loc="outside upper center", ncol=3)
    return [style.save(fig, out, "elo_adjudication_sensitivity")]


def _scores(results: dict[str, Any], out: Path) -> list[Path]:
    from matplotlib.patches import Rectangle

    e12 = _e12(results)
    if e12 is None:
        return []
    order = [r["player"] for r in e12["ratings"]]
    index = {p: i for i, p in enumerate(e12["players"])}
    observed = np.array(
        [[np.nan if x is None else x for x in row] for row in e12["observed_score"]]
    )
    games = np.array(e12["games_matrix"])
    idx = [index[p] for p in order]
    m = observed[np.ix_(idx, idx)]
    g = games[np.ix_(idx, idx)]
    played = g[~np.isnan(m)]
    uniform = played.size > 0 and bool(np.all(played == played[0]))
    fig, ax = style.subplots(height=6.45)
    ax.set_facecolor("#f4f4f4")
    image = ax.imshow(np.ma.masked_invalid(m), cmap=style.SIGNED_CMAP, vmin=0, vmax=1)
    for i in range(len(order)):
        for j in range(len(order)):
            if np.isnan(m[i, j]):
                ax.add_patch(
                    Rectangle(
                        (j - 0.5, i - 0.5),
                        1,
                        1,
                        facecolor="none",
                        edgecolor=style.LIGHT_GREY,
                        linewidth=0,
                        hatch="///",
                    )
                )
                ax.text(j, i, "–", ha="center", va="center", color=style.GREY)
                continue
            text = f"{m[i, j]:.2f}" if uniform else f"{m[i, j]:.2f}\n{g[i, j]}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=style.LABEL_SIZE,
                color=style.contrast_text(image.cmap(image.norm(m[i, j]))[:3]),
                linespacing=1.0,
            )
    ax.set_xticks(range(len(order)), order, rotation=55, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(order)), order)
    ax.set_xticks(np.arange(len(order) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(order) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("column player (opponent)")
    ax.set_ylabel("row player")
    bar = fig.colorbar(image, ax=ax, shrink=0.75, aspect=25, pad=0.02)
    note = f"; {int(played[0])} games per pairing" if uniform else "; second line: games"
    bar.set_label(f"Mean row score (hatched: not played{note})")
    return [style.save(fig, out, "score_matrix")]


def _scaling(results: dict[str, Any], out: Path) -> list[Path]:
    from gnn_chess.rating.players import BY_NAME
    from gnn_chess.rating.scaling import wls

    e12, e13 = _e12(results), _e13(results)
    if e12 is None or e13 is None or "depth_family" not in e13:
        return []
    boot = json.loads((ROOT / e12["bootstrap_file"]).read_text(encoding="utf-8"))
    players = e13["players"]
    depth = e13["depth_family"]["players"]
    xs = np.array([math.log10(players[n]["evaluations_per_move"]) for n in depth])
    matrix = np.array([boot[n] for n in depth]).T
    w = 1.0 / np.maximum(np.var(matrix, axis=0), 1.0)
    grid = np.linspace(xs.min() - 0.2, xs.max() + 0.2, 60)
    lines = np.array([a + b * grid for a, b in (wls(xs, row, w) for row in matrix)])
    fit = e13["depth_family"]["elo_vs_log10_evaluations"]
    depth_colour = GROUP_COLOURS["gnn-depth"]
    fig, ax = style.subplots(height=3.0)
    ax.fill_between(
        10**grid,
        *np.percentile(lines, [2.5, 97.5], axis=0),
        color=depth_colour,
        alpha=0.12,
        lw=0,
        label="95% bootstrap band of the fit",
    )
    ax.plot(
        10**grid,
        fit["intercept"] + fit["slope"] * grid,
        color=depth_colour,
        lw=1.2,
        label=f"depth-family fit: {fit['slope']:.0f} Elo per decade",
    )
    ratings = {r["player"]: r for r in e12["ratings"]}
    ax.plot(
        [players[n]["evaluations_per_move"] for n in depth],
        [ratings[n]["elo"] for n in depth],
        color=depth_colour,
        lw=0.8,
        ls=":",
        label="depth family, step by step",
    )
    others = [n for n in players if n not in depth]
    markers = dict(zip(others, "sDP^vX*", strict=False))
    for name, p in players.items():
        r = ratings[name]
        colour = GROUP_COLOURS[BY_NAME[name].group]
        x = p["evaluations_per_move"]
        in_depth = name in depth
        style.point_interval(
            ax,
            x,
            r["elo"],
            r["low"],
            r["high"],
            colour,
            marker="o" if in_depth else markers.get(name, "o"),
            size=4.5,
            linewidth=1.0 if in_depth else 0.8,
            alpha=1.0 if in_depth else 0.85,
            label=None if in_depth else name,
        )
        if in_depth:
            offset = DEPTH_LABEL_OFFSETS.get(name, (5, 4))
            ax.annotate(
                name.removeprefix("gnn-"),
                (x, r["elo"]),
                textcoords="offset points",
                xytext=offset,
                fontsize=style.LABEL_SIZE,
                color=colour,
                fontweight="bold",
            )
    ax.set_xscale("log")
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    low, high = ax.get_ylim()
    if high - low < 100:
        mid = (high + low) / 2
        ax.set_ylim(mid - 50, mid + 50)
    ax.set_xlabel("positions evaluated per agent move (log scale)")
    ax.set_ylabel("internal Elo (random = 0)")
    style.grid(ax, "both")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return [style.save(fig, out, "elo_scaling")]


def _cost(results: dict[str, Any], out: Path) -> list[Path]:
    e13 = _e13(results)
    if e13 is None or "beam_model" not in e13:
        return []
    measured = e13["beam_model"]["measured"]
    predicted = e13["beam_model"]["predicted"]
    names = list(measured)
    horizons = [int(n.rsplit("h", 1)[1]) for n in names]
    fig, ax = style.subplots(width=style.NARROW_WIDTH, height=2.3)
    ax.plot(
        horizons,
        [predicted[n] for n in names],
        ls=(0, (3, 1.5)),
        marker="s",
        ms=5,
        mfc="white",
        mec=style.MODEL,
        color=style.MODEL,
        lw=0.9,
        label="beam model (from measured h1, h2)",
    )
    ax.plot(
        horizons,
        [measured[n] for n in names],
        marker="o",
        ms=3.5,
        color=style.AGENT,
        lw=1.2,
        label="measured",
    )
    ax.set_yscale("log")
    ax.set_xticks(
        horizons,
        [f"{h}\nbeams {DEPTH_BEAMS[h]}" if h in DEPTH_BEAMS else f"{h}\n" for h in horizons],
    )
    ax.set_xlabel("planning horizon (plies)")
    ax.set_ylabel("positions evaluated per move")
    style.grid(ax, "y")
    ax.legend(loc="lower right")
    return [style.save(fig, out, "cost_growth")]


FIGURES = (
    Figure("elo_ladder", "Internal Elo ladder with 95% bootstrap intervals (E12).", _ladder),
    Figure(
        "elo_adjudication_sensitivity",
        "Internal ratings for the recorded material adjudication and the two archived "
        "sensitivity fits that score adjudicated games as draws or omit them (E12). "
        "The three markers are point estimates; the range line is not an interval estimate.",
        _adjudication_sensitivity,
    ),
    Figure("score_matrix", "Observed pairwise scores and game counts (E12).", _scores),
    Figure(
        "elo_scaling",
        "Internal Elo against positions evaluated per move, with the "
        "depth-family fit and its bootstrap band (E13).",
        _scaling,
    ),
    Figure(
        "cost_growth",
        "Positions evaluated per move against horizon: measured and the analytic beam model (E13).",
        _cost,
    ),
)
