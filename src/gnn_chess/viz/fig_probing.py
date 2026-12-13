"""Probing against hard-to-distinguish opponent types (E17).

Two figures read the receipt (``output/results.json``): how distinguishable
the shrunk types are and what weighting the information gain buys in
identification and score, and what it costs in changed decisions and expected
cost. Epistemic quantities are dark red and pragmatic costs dark grey, as everywhere.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from gnn_chess.viz import style
from gnn_chess.viz.figures import Figure

#: omega = 0 is the pragmatic reference (grey); larger weights are darker greens.
OMEGA_COLOURS = {0.0: style.REFERENCE, 1.0: style.tint(style.EPISTEMIC, 0.62)}
OMEGA_COLOURS |= {4.0: style.tint(style.EPISTEMIC, 0.32), 16.0: style.EPISTEMIC}
COST_COLOURS = {1.0: style.tint(style.COST, 0.62), 4.0: style.tint(style.COST, 0.32)}
COST_COLOURS |= {16.0: style.COST}
#: Benefit in panel (c): the truth's posterior after 10 opponent moves.
IDENTIFICATION_MEASURE = "posterior_10"
#: Horizontal offsets (axis units) that keep the omega series apart at one s.
DODGE = {1.0: -0.045, 4.0: 0.0, 16.0: 0.045}
MARKERS = {1.0: "o", 4.0: "s", 16.0: "D"}


def _e17(results: dict[str, Any]) -> dict[str, Any] | None:
    entry = results.get("experiments", {}).get("E17")
    return None if entry is None else dict(entry["result"])


def _sx(s: float) -> float:
    """Axis position of shrinkage ``s``: ``-log10(1 - s)``, the log of the remaining separation.

    The type weights' differences scale with ``1 - s``. On a logarithmic
    vertical axis, a power law in that remaining separation is a straight line.
    """
    return -math.log10(1.0 - s)


def _s_axis(ax: Any, shrinkages: list[float]) -> None:
    ticks = [_sx(s) for s in shrinkages]
    ax.set_xticks(ticks, [f"{s:g}" for s in shrinkages])
    ax.set_xlim(min(ticks) - 0.12, max(ticks) + 0.12)
    ax.set_xlabel(r"Shrinkage $s$ (spacing: $-\log_{10}(1-s)$)")


def _benefit_panel(
    ax: Any, rows: list[dict[str, Any]], shrinkages: list[float], least: float
) -> None:
    """Benefits with intervals; the y range is at least ``±least`` so zero reads as zero."""
    ax.axhline(0, color="#555555", lw=0.6, zorder=1)
    reach = max([least] + [abs(b[k]) for b in rows for k in ("low", "high")])
    ax.set_ylim(-1.15 * reach, 1.15 * reach)
    for w in sorted({b["weight"] for b in rows}):
        points = sorted((b for b in rows if b["weight"] == w), key=lambda b: b["shrinkage"])
        xs = [_sx(b["shrinkage"]) + DODGE.get(w, 0.0) for b in points]
        ax.plot(xs, [b["benefit"] for b in points], "-", color=OMEGA_COLOURS[w], lw=0.8, alpha=0.9)
        for x, b in zip(xs, points, strict=True):
            style.point_interval(
                ax,
                x,
                b["benefit"],
                b["low"],
                b["high"],
                OMEGA_COLOURS[w],
                marker=MARKERS[w],
                size=4.4,
            )
    _s_axis(ax, shrinkages)
    style.grid(ax, "y")


def _spread(values: list[float], gap: float) -> list[float]:
    """Label heights at least ``gap`` apart, moved as little as possible from ``values``."""
    order = np.argsort(values)
    placed = np.asarray(values, dtype=float)[order]
    for _ in range(50):
        moved = False
        for i in range(1, len(placed)):
            if placed[i] - placed[i - 1] < gap - 1e-12:
                middle = 0.5 * (placed[i] + placed[i - 1])
                placed[i - 1], placed[i] = middle - gap / 2, middle + gap / 2
                moved = True
        if not moved:
            break
    out = np.empty_like(placed)
    out[order] = placed
    return [float(v) for v in out]


def _omega_handles(weights: list[float]) -> list[Any]:
    handles = [
        style.handle(style.REFERENCE, "ω = 0 (reference)", marker="none", ls="--"),
    ]
    handles += [
        style.handle(OMEGA_COLOURS[w], f"ω = {w:g}", marker=MARKERS[w]) for w in weights if w > 0
    ]
    return handles


def _distinguishability(results: dict[str, Any], out: Path) -> list[Path]:
    e17 = _e17(results)
    if e17 is None or not e17.get("cells"):
        return []
    shrinkages = [float(s) for s in e17["protocol"]["shrinkages"]]
    weights = [float(w) for w in e17["protocol"]["weights"]]
    fig, axes = style.subplots(2, 2, height=5.25)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # (a) distinguishability against s (nats, log scale).
    rows = sorted(e17["distinguishability"], key=lambda d: d["shrinkage"])
    xs = [_sx(d["shrinkage"]) for d in rows]
    series = (
        ("js_typed", "JS divergence", style.INK, "-", "o"),
        (
            "information_typed",
            "I(type; reply)",
            style.EPISTEMIC,
            "-",
            "s",
        ),
        ("headroom_typed", "probing headroom", style.EPISTEMIC, ":", "^"),
    )
    for key, label, colour, ls, marker in series:
        ax_a.plot(
            xs,
            [d[key] for d in rows],
            ls=ls,
            marker=marker,
            color=colour,
            ms=3.6,
            mec="white",
            mew=0.4,
            label=label,
        )
    ax_a.set_yscale("log")
    ax_a.set_ylabel("nats per opponent reply")
    _s_axis(ax_a, shrinkages)
    style.grid(ax_a, "y")
    ax_a.legend(loc="lower left", handlelength=1.6)
    style.panel(ax_a, "a", "Distinguishability")

    # (b) the truth's mean posterior after each opponent move, omega = 0 and the largest.
    top = max(weights)
    cells = {(c["shrinkage"], c["weight"]): c for c in e17["cells"]}
    window = len(next(iter(cells.values()))["posterior_curve"]) - 1
    moves = np.arange(window + 1)
    label_at: list[float] = []
    for s in shrinkages:
        for w, ls in ((0.0, "--"), (top, "-")):
            c = cells.get((s, w))
            if c is None:
                continue
            colour = OMEGA_COLOURS[w]
            ax_b.fill_between(
                moves,
                c["posterior_curve_low"],
                c["posterior_curve_high"],
                color=colour,
                alpha=0.13,
                lw=0,
            )
            ax_b.plot(moves, c["posterior_curve"], ls=ls, color=colour, lw=1.0)
        ends = [cells[(s, w)]["posterior_curve"][-1] for w in (0.0, top) if (s, w) in cells]
        label_at.append(float(np.mean(ends)))
    for s, y in zip(shrinkages, _spread(label_at, 0.055), strict=True):
        ax_b.annotate(
            f"s = {s:g}",
            (window, y),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize=style.LABEL_SIZE,
            annotation_clip=False,
        )
    ax_b.set_xlim(0, window + 4)
    ax_b.set_ylim(0, 1)
    ax_b.set_xticks(range(0, window + 1, 5))
    ax_b.set_xlabel("opponent moves observed")
    ax_b.set_ylabel("True-type posterior probability")
    ax_b.axhline(0.25, color=style.GRID, lw=0.8, zorder=0)
    style.grid(ax_b, "y")
    style.panel(ax_b, "b", "Identification")

    # (c), (d) probing benefit against s: omega minus omega = 0, paired.
    _benefit_panel(ax_c, e17["benefits"][IDENTIFICATION_MEASURE], shrinkages, least=0.05)
    ax_c.set_ylabel("Δ true-type posterior at reply 10")
    style.panel(ax_c, "c", "Benefit to identification")
    _benefit_panel(ax_d, e17["benefits"]["score"], shrinkages, least=0.05)
    ax_d.set_ylabel("Δ score\n(points per game)")
    style.panel(ax_d, "d", "Benefit to score")
    fig.legend(
        handles=[
            *_omega_handles(weights),
            style.handle(style.GREY, "95% pointwise interval"),
        ],
        loc="outside lower center",
        ncol=3,
    )
    return [style.save(fig, out, "probing_distinguishability")]


def _cost(results: dict[str, Any], out: Path) -> list[Path]:
    e17 = _e17(results)
    if e17 is None or not e17.get("cells"):
        return []
    shrinkages = [float(s) for s in e17["protocol"]["shrinkages"]]
    weights = [float(w) for w in e17["protocol"]["weights"] if w > 0]
    fig, axes = style.subplots(1, 3, height=2.8)
    panels = (
        ("changed_fraction", 100.0, "decisions changed (%)", OMEGA_COLOURS, "Choices changed"),
        ("cost_per_decision", 1.0, "nats per decision", COST_COLOURS, "Expected cost paid"),
        ("information_per_decision", 1.0, "nats per decision", OMEGA_COLOURS, "Information bought"),
    )
    for k, (ax, (key, scale, ylabel, colours, title)) in enumerate(zip(axes, panels, strict=True)):
        point_key = key if key == "changed_fraction" else f"{key}_nats"
        for w in weights:
            cells = sorted(
                (c for c in e17["cells"] if c["weight"] == w), key=lambda c: c["shrinkage"]
            )
            xs = [_sx(c["shrinkage"]) + DODGE.get(w, 0.0) for c in cells]
            ys = [scale * c[point_key] for c in cells]
            ax.plot(xs, ys, "-", color=colours[w], lw=0.8, alpha=0.9)
            for x, y, c in zip(xs, ys, cells, strict=True):
                style.point_interval(
                    ax,
                    x,
                    y,
                    scale * c[f"{key}_low"],
                    scale * c[f"{key}_high"],
                    colours[w],
                    marker=MARKERS[w],
                    size=4.4,
                )
        ax.set_ylim(bottom=0)
        ax.set_ylabel(ylabel)
        _s_axis(ax, shrinkages)
        style.grid(ax, "y")
        style.panel(ax, "abc"[k], title)
    handles = [style.handle(style.INK, f"ω = {w:g}", marker=MARKERS[w]) for w in weights]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles))
    return [style.save(fig, out, "probing_cost")]


def _archived_scores(results: dict[str, Any], out: Path) -> list[Path]:
    e17 = results.get("archived_analysis", {}).get("e17")
    if e17 is None:
        return []
    cells = sorted(e17["cells"], key=lambda c: c["shrinkage"])
    shrinkages = [c["shrinkage"] for c in cells]
    xs = [_sx(s) for s in shrinkages]
    fig, axes = style.subplots(2, 2, height=4.95)
    measures = (
        ("paired_brier_delta", "Brier score", "Δ Brier score", style.AGENT, "o"),
        ("paired_log_loss_delta", "Log loss", "Δ log loss (nats)", style.AGENT, "s"),
        ("paired_score_delta", "Game score", "Δ points per game", style.COST, "D"),
    )
    for k, (ax, (key, title, ylabel, colour, marker)) in enumerate(
        zip(axes.flat[:3], measures, strict=True)
    ):
        values = [c[key] for c in cells]
        ax.axhline(0, color=style.REFERENCE, lw=0.7)
        ax.plot(xs, values, color=colour, marker=marker, markersize=5)
        _s_axis(ax, shrinkages)
        ax.set_ylabel(ylabel)
        reach = max(max(abs(value) for value in values) * 1.28, 0.015)
        ax.set_ylim(-reach, reach)
        style.grid(ax, "y")
        style.panel(ax, "abc"[k], title)
        if key == "paired_score_delta" and all(value == 0.0 for value in values):
            ax.text(
                0.5,
                0.68,
                "Mean score difference: 0 at each setting",
                transform=ax.transAxes,
                ha="center",
                color=style.INK,
            )

    ax = axes[1, 1]
    for key, label, colour, marker in (
        ("reached_ten_reference", "ω = 0", style.REFERENCE, "o"),
        ("reached_ten_weight", "ω = 16", style.EPISTEMIC, "D"),
    ):
        ax.plot(xs, [c[key] for c in cells], color=colour, marker=marker, label=label)
    maximum = max(c["pairs"] for c in cells)
    ax.axhline(maximum, color=style.REFERENCE, lw=0.7, ls=":")
    ax.set_ylim(0, maximum * 1.08)
    ax.set_ylabel("Games reaching 10 replies")
    _s_axis(ax, shrinkages)
    style.grid(ax, "y")
    style.panel(ax, "d", "Observed checkpoint support")
    ax.legend(loc="lower right")
    return [style.save(fig, out, "probing_archived_scores")]


FIGURES = (
    Figure(
        "probing_distinguishability",
        "E17: (a) distinguishability of the opponent types against the shrinkage s of their "
        "weights toward the mean, in nats per opponent reply on a log scale: the mean "
        "Jensen-Shannon divergence between the three typed hypotheses (black), the information "
        "a reply carries about the type under a uniform prior on them (dark red) and the probing "
        "headroom, the most informative agent move's information minus the average move's "
        "(dotted), over 64 fixed positions; (b) the true type's mean posterior probability after "
        "each opponent move (0 to 20; the prior is 0.25) for omega = 0 (dashed grey) and "
        "omega = 16 (solid dark red) at each s, with 95% bootstrap bands; (c) and (d) the paired "
        "benefit of omega = 1, 4, 16 over omega = 0 in the truth's posterior after 10 opponent "
        "moves and in score (points per game), with 95% bootstrap intervals. The s axis is "
        "spaced by log(1 - s); 96 games per (s, omega).",
        _distinguishability,
    ),
    Figure(
        "probing_cost",
        "E17: what weighting the information gain costs against the shrinkage s of the type "
        "weights (axis spaced by log(1 - s)): (a) the percentage of decisions where omega = 1, "
        "4, 16 chose differently from omega = 0 on the same evaluations; (b) the expected cost "
        "paid (dark grey) and (c) the information about the type bought (dark red), in nats per "
        "decision; means over 96 games per (s, omega) with 95% bootstrap intervals.",
        _cost,
    ),
    Figure(
        "probing_archived_scores",
        "E17: paired descriptive Brier, log-loss and game-score differences for ω = 16 "
        "minus ω = 0 across the archived 96 pairs per shrinkage. Forecast scoring uses the "
        "posterior at ten replies with carry-forward for earlier endings. The fourth panel "
        "shows how many games in each condition reached ten replies. No intervals are drawn.",
        _archived_scores,
    ),
)
