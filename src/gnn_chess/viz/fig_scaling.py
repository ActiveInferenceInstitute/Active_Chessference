"""Functional form of strength scaling (E15).

Three figures read E15 and E14 in the receipt (``output/results.json``) and
E14's joint bootstrap replicates. The bands are refitted with
``e15_scaling_forms.fit_set``, the function the analysis itself uses, so a
drawn band is the band analysed. Ratings are internal to the tournament pool
(random mover = 0), not FIDE Elo.

Colours follow ``gnn_chess.viz.style``: measured depth-family ratings are
indigo, the other configurations are open ink markers, and costs beyond the
observed range are shaded. The four laws need four hues where they share a
panel; none is indigo, and the line (E13's law) is the reference grey.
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
FORM_COLOURS = {
    "linear": style.REFERENCE,
    "quadratic": style.TEAL,
    "power": style.WINE,
    "logistic": style.OLIVE,
}
FORM_STYLES: dict[str, Any] = {
    "linear": (0, (1, 1.2)),
    "quadratic": "-",
    "power": (0, (4, 1.5)),
    "logistic": (0, (4, 1.2, 1, 1.2)),
}
SET_TITLES = {
    "depth_width": "depth and width: h1, h2 and the grid",
    "all_gnn": "every searching GNN configuration",
}
SET_SHORT = {"depth_width": "depth and width", "all_gnn": "all searching GNN"}
DEPTH_LABELS = {"gnn-h1": "h1", "gnn-h2": "h2", "gnn-h3": "h3", "gnn-h4": "h4"}
#: Label placement at a depth point's interval end: h3 and h4 sit close in cost, so h3 is
#: labelled above its interval and h4 below and to the left (clear of gnn-h3-b8).
LABEL_SIDES = {"gnn-h3": ("high", "center", 0), "gnn-h4": ("low", "right", 1)}
MEASURED = style.GROUP_COLOURS["gnn-depth"]
GRID_POINTS = 241
MARGIN = 0.25  # decades drawn beyond the observed range (shaded: extrapolation)
#: Forms below this Akaike weight in a set are left out of its marginal-returns panel.
MIN_WEIGHT = 0.1
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _entries(results: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    experiments = results.get("experiments", {})
    if "E15" not in experiments or "E14" not in experiments:
        return None
    return dict(experiments["E15"]["result"]), dict(experiments["E14"]["result"])


def _forms(e15: dict[str, Any]) -> list[str]:
    """The laws in the canonical order of ``forms.FORMS`` (the receipt's keys are sorted)."""
    from gnn_chess.rating.forms import FORMS

    return [f for f in FORMS if f in e15["forms"]]


def _sets(e15: dict[str, Any]) -> list[str]:
    return [s for s in SET_TITLES if s in e15["evaluations"]]


def _bands(
    e15: dict[str, Any], e14: dict[str, Any], name: str, root: Path
) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    from gnn_chess.experiments.e15_scaling_forms import bands, fit_set

    block = e15["evaluations"][name]
    boot = json.loads((root / e15["source"]["bootstrap_file"]).read_text(encoding="utf-8"))
    fits = fit_set(block["players"], "evaluations_per_move", e14, boot, e15["source"]["replicates"])
    grid = np.linspace(fits.x.min() - MARGIN, fits.x.max() + MARGIN, GRID_POINTS)
    return grid, bands(fits, grid)


def _shade_extrapolation(ax: Any, block: dict[str, Any], grid: np.ndarray) -> None:
    low, high = block["cost_range"]
    for a, b in ((10 ** grid[0], low), (high, 10 ** grid[-1])):
        ax.axvspan(a, b, color=style.GRID, alpha=0.8, lw=0, zorder=0)
    ax.set_xlim(10 ** grid[0], 10 ** grid[-1])


def _points(ax: Any, e14: dict[str, Any], players: list[str], label: bool) -> None:
    ratings = {r["player"]: r for r in e14["joint_ratings"]}
    compute = e14["compute"]
    for player in players:
        r, x = ratings[player], compute[player]["evaluations_per_move"]
        depth = player in DEPTH_LABELS
        style.point_interval(
            ax,
            x,
            r["elo"],
            r["low"],
            r["high"],
            MEASURED if depth else style.INK,
            marker="o" if depth else "s",
            size=3.6 if depth else 2.8,
            filled=depth,
            linewidth=0.8 if depth else 0.5,
            alpha=1.0 if depth else 0.7,
        )
        if depth and label:
            end, ha, dx = LABEL_SIDES.get(player, ("low", "center", 0))
            above = end == "high"
            ax.annotate(
                DEPTH_LABELS[player],
                (x, r[end]),
                textcoords="offset points",
                xytext=(dx, 2 if above else -2),
                ha=ha,
                va="bottom" if above else "top",
                fontsize=style.LABEL_SIZE,
                color=MEASURED,
                fontweight="bold",
            )


def build_scaling_forms(results: dict[str, Any], out: Path, root: Path = ROOT) -> list[Path]:
    entries = _entries(results)
    if entries is None or not _sets(entries[0]):
        return []
    e15, e14 = entries
    sets = _sets(e15)
    forms = _forms(e15)
    fig, axes = style.subplots(
        len(sets),
        len(forms),
        height=2.0 * len(sets) + 0.35,
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    ratings = {r["player"]: r for r in e14["joint_ratings"]}
    players = {p for name in sets for p in e15["evaluations"][name]["players"]}
    for row, name in enumerate(sets):
        block = e15["evaluations"][name]
        grid, curves = _bands(e15, e14, name, root)
        n = 10**grid
        for col, form in enumerate(forms):
            ax = axes[row, col]
            entry = block["forms"][form]
            colour = FORM_COLOURS[form]
            for other in forms:
                if other != form:
                    ax.plot(n, curves[other]["elo"], color=style.LIGHT_GREY, lw=0.7, zorder=1)
            c = curves[form]
            ax.fill_between(
                n, c["elo_low"], c["elo_high"], color=style.tint(colour, 0.72), lw=0, zorder=1
            )
            ax.plot(n, c["elo"], color=colour, lw=1.4, zorder=2)
            _points(ax, e14, block["players"], label=row == 0 and col == 0)
            if "saturation" in entry and entry["saturation"]["cost"] <= n[-1]:
                ax.axvline(
                    entry["saturation"]["cost"], color=colour, lw=0.9, ls=(0, (1, 1.5)), zorder=1
                )
            ax.text(
                0.04,
                0.96,
                f"w = {entry['akaike_weight']:.2f}\nselected {entry['selected_fraction']:.0%}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=style.LABEL_SIZE,
                color=colour,
                fontweight="bold",
            )
            _shade_extrapolation(ax, block, grid)
            ax.set_xscale("log")
            style.grid(ax, "y")
            style.panel(ax, LETTERS[row * len(forms) + col], e15["forms"][form]["label"])
        axes[row, 0].set_ylabel(f"{SET_SHORT[name]} ({block['n']})\ninternal Elo")
    fig.supxlabel("Positions evaluated per move", fontsize=style.RC["axes.labelsize"])
    lows = [ratings[p]["low"] for p in players]
    highs = [ratings[p]["high"] for p in players]
    axes[0, 0].set_ylim(min(lows) - 80, max(highs) + 40)
    handles = [
        style.handle(MEASURED, "depth family h1–h4, 95% interval"),
        style.handle(
            style.INK,
            "other configurations",
            marker="s",
            ms=3.5,
            mfc="white",
            mec=style.INK,
            mew=0.9,
            alpha=0.7,
        ),
        style.patch(style.tint(style.GREY, 0.6), "95% bootstrap band of the law"),
        style.handle(style.LIGHT_GREY, "the other laws", marker=None),
        style.handle(style.GREY, "90% of the fitted gain", marker=None, ls=(0, (1, 1.5))),
        style.patch(style.GRID, "beyond the observed costs"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    return [style.save(fig, out, "scaling_forms")]


def _marginal_panel(
    ax: Any, e15: dict[str, Any], e14: dict[str, Any], name: str, root: Path
) -> tuple[float, float, list[tuple[str, float, float]]]:
    """Draw one set; return the observed-step range and the in-range peak of every law."""
    block = e15["evaluations"][name]
    grid, curves = _bands(e15, e14, name, root)
    n = 10**grid
    shown = [f for f in curves if block["forms"][f]["akaike_weight"] >= MIN_WEIGHT]
    inside = (grid >= block["log10_cost_range"][0]) & (grid <= block["log10_cost_range"][1])
    peaks = []
    for form in shown:
        c = curves[form]
        colour = FORM_COLOURS[form]
        ax.fill_between(
            n, c["per_doubling_low"], c["per_doubling_high"], color=colour, alpha=0.16, lw=0
        )
        ax.plot(n, c["per_doubling"], color=colour, lw=1.4, ls=FORM_STYLES[form])
        weight = block["forms"][form]["akaike_weight"]
        top = int(np.argmax(np.where(inside, c["per_doubling"], -np.inf)))
        peaks.append((form, float(c["per_doubling"][top]), float(n[top])))
        ax.plot([], [], color=colour, ls=FORM_STYLES[form], label=f"w = {weight:.2f}")
    compute = e14["compute"]
    low, high = 0.0, 0.0
    for step in block["steps"]:
        observed = step["observed"]
        if observed is None:
            continue
        lo = compute[step["from"]]["evaluations_per_move"]
        hi = compute[step["to"]]["evaluations_per_move"]
        mid = math.sqrt(lo * hi)
        value, (bottom, top_) = observed["per_doubling"], observed["interval"]
        ax.plot([lo, hi], [value, value], color=MEASURED, lw=0.7, alpha=0.5, zorder=3)
        style.point_interval(ax, mid, value, bottom, top_, MEASURED, marker="D", size=4.5)
        ax.annotate(
            f"{DEPTH_LABELS.get(step['from'], step['from'])}→"
            f"{DEPTH_LABELS.get(step['to'], step['to'])}",
            (mid, top_),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=style.LABEL_SIZE,
            color=MEASURED,
            fontweight="bold",
        )
        low, high = min(low, bottom), max(high, top_)
    ax.axhline(0, color=style.GREY, lw=0.6, ls=":")
    _shade_extrapolation(ax, block, grid)
    ax.set_xscale("log")
    style.grid(ax, "y")
    ax.legend(loc="center right", title="Akaike weight")
    return low, high, peaks


def build_marginal_returns(results: dict[str, Any], out: Path, root: Path = ROOT) -> list[Path]:
    entries = _entries(results)
    if entries is None or not _sets(entries[0]):
        return []
    e15, e14 = entries
    sets = _sets(e15)
    fig, axes = style.subplots(1, len(sets), height=2.9, sharey=True, squeeze=False)
    drawn = []
    for k, (ax, name) in enumerate(zip(axes[0], sets, strict=True)):
        drawn.append(_marginal_panel(ax, e15, e14, name, root))
        block = e15["evaluations"][name]
        style.panel(ax, LETTERS[k], f"{SET_TITLES[name]} ({block['n']})")
    # The axis covers the observed steps with room to spare; a law whose in-range peak
    # lies above it (a near-step logistic) is clipped and its peak is written in.
    low = min(min(d[0] for d in drawn), -20.0)
    high = 3.0 * max(d[1] for d in drawn)
    for ax, (_, _, peaks) in zip(axes[0], drawn, strict=True):
        for form, value, cost in peaks:
            if value > high:
                ax.annotate(
                    f"peak {value:.0f}\nat {cost:.0f}",
                    (cost, high),
                    textcoords="offset points",
                    xytext=(14, -4),
                    va="top",
                    fontsize=style.LABEL_SIZE,
                    color=FORM_COLOURS[form],
                )
    axes[0, 0].set_ylim(low - 10, high)
    axes[0, 0].set_ylabel("Elo per doubling of positions evaluated")
    fig.supxlabel("Positions evaluated per move", fontsize=style.RC["axes.labelsize"])
    shown = [
        f
        for f in _forms(e15)
        if any(e15["evaluations"][n]["forms"][f]["akaike_weight"] >= MIN_WEIGHT for n in sets)
    ]
    handles = [
        style.handle(
            FORM_COLOURS[f], e15["forms"][f]["label"], marker=None, ls=FORM_STYLES[f], lw=1.4
        )
        for f in shown
    ] + [style.handle(MEASURED, "E14 depth step, 95% interval", marker="D", ls="none")]
    fig.legend(handles=handles, loc="outside upper center", ncol=min(3, len(handles)))
    return [style.save(fig, out, "marginal_returns")]


def build_scaling_selection(results: dict[str, Any], out: Path, root: Path = ROOT) -> list[Path]:
    entries = _entries(results)
    if entries is None or not _sets(entries[0]):
        return []
    e15, _ = entries
    sets = _sets(e15)
    forms = _forms(e15)
    fig, axes = style.subplots(1, len(sets), height=2.3, sharey=True, squeeze=False)
    height = 0.27
    for k, (ax, name) in enumerate(zip(axes[0], sets, strict=True)):
        block = e15["evaluations"][name]
        for i, form in enumerate(forms[::-1]):
            entry = block["forms"][form]
            colour = FORM_COLOURS[form]
            bars: tuple[tuple[float, dict[str, Any]], ...] = (
                (entry["akaike_weight"], {"color": colour, "lw": 0}),
                (
                    entry["akaike_weight_full_covariance"],
                    {"color": style.tint(colour, 0.55), "lw": 0},
                ),
                (
                    entry["selected_fraction"],
                    {"color": "white", "edgecolor": colour, "hatch": "//////", "lw": 0.6},
                ),
            )
            for j, (value, bar_style) in enumerate(bars):
                y = i + (1 - j) * height
                ax.barh(y, value, height * 0.9, **bar_style)
                ax.text(value + 0.015, y, f"{value:.2f}", va="center", fontsize=style.LABEL_SIZE)
        ax.set_yticks(range(len(forms)), [e15["forms"][f]["label"] for f in forms[::-1]])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 1.0)
        style.grid(ax, "x")
        style.panel(ax, LETTERS[k], f"{SET_TITLES[name]} ({block['n']})")
    fig.supxlabel(
        "Akaike weight, or share of bootstrap replicates", fontsize=style.RC["axes.labelsize"]
    )
    handles = [
        style.patch(style.GREY, "Akaike weight"),
        style.patch(style.tint(style.GREY, 0.55), "Akaike weight, full covariance"),
        style.patch(
            "white",
            f"lowest AICc in bootstrap replicates (of {e15['source']['replicates']})",
            edgecolor=style.GREY,
            hatch="//////",
        ),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
    return [style.save(fig, out, "scaling_selection")]


FIGURES = (
    Figure(
        "scaling_forms",
        "Internal Elo against positions evaluated per move: each candidate law (columns) on "
        "each configuration set (rows) with its 95% bootstrap band, Akaike weight w and the "
        "share of bootstrap replicates in which it has the lowest AICc; the other laws in "
        "grey, the 90% point of each saturating law dotted, costs beyond the observed range "
        "shaded (E15).",
        build_scaling_forms,
    ),
    Figure(
        "marginal_returns",
        "Marginal Elo per doubling of positions evaluated implied by the laws with Akaike "
        "weight of at least 0.1, with 95% bootstrap bands, beside E14's observed depth steps "
        "(E15).",
        build_marginal_returns,
    ),
    Figure(
        "scaling_selection",
        "Akaike weight, full-covariance Akaike weight and bootstrap selection frequency of "
        "each candidate law, on both configuration sets (E15).",
        build_scaling_selection,
    ),
)
