"""Figures for M12 learning (E10): beta recovery, habit recovery, reliability."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from gnn_chess.viz import style
from gnn_chess.viz.figures import Figure


def _e10(results: dict[str, Any]) -> dict[str, Any] | None:
    entry = results.get("experiments", {}).get("E10")
    return None if entry is None else entry["result"]


def beta_recovery(results: dict[str, Any], out: Path) -> list[Path]:
    data = _e10(results)
    if data is None:
        return []
    rows = sorted(data["beta_recovery"], key=lambda r: (r["true_beta"], r["type"]))
    fig, ax = style.subplots(height=2.2)
    top = 0.0
    labels = []
    for i, r in enumerate(rows):
        colour = style.TYPE_COLOURS.get(r["type"], style.SEQUENCE[i % len(style.SEQUENCE)])
        reps = r["replicates"]
        offsets = np.linspace(-0.27, 0.27, len(reps)) if len(reps) > 1 else np.zeros(1)
        ax.plot(
            [i - 0.38, i + 0.38],
            [r["true_beta"]] * 2,
            color=style.INK,
            lw=0.9,
            ls=(0, (3, 1.5)),
            zorder=2,
        )
        for dx, rep in zip(offsets, reps, strict=True):
            lo, hi = rep["interval95"]
            style.point_interval(ax, i + dx, rep["estimate"], lo, hi, colour, size=4.5)
            top = max(top, hi)
        labels.append(f"{r['type']}\ntrue β = {r['true_beta']:g}")
    ax.set_xticks(range(len(rows)), labels)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(0, max(top, max(r["true_beta"] for r in rows)) * 1.12)
    ax.set_ylabel("estimated precision β")
    style.grid(ax, "y")
    handles = [
        style.handle(
            style.GREY, "maximum-likelihood estimate with 95% bootstrap interval, per replicate"
        ),
        style.handle(style.INK, "true β", marker="", lw=0.9, ls=(0, (3, 1.5))),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
    return [style.save(fig, out, "e10_beta_recovery")]


def reliability(results: dict[str, Any], out: Path) -> list[Path]:
    data = _e10(results)
    if data is None:
        return []
    checkpoints = sorted(data["calibration"]["checkpoints"].items(), key=lambda kv: int(kv[0]))
    fig, axes = style.subplots(1, len(checkpoints), height=2.3, sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    largest = max(b["count"] for _, report in checkpoints for b in report["bins"])
    for k, (ax, (t, report)) in enumerate(zip(axes, checkpoints, strict=True)):
        ax.plot([0, 1], [0, 1], color=style.GREY, lw=0.7, ls=(0, (3, 1.5)), zorder=1)
        bins = [b for b in report["bins"] if b["count"]]
        x = [b["confidence"] for b in bins]
        y = [b["accuracy"] for b in bins]
        ax.plot(x, y, color=style.AGENT, lw=0.8, alpha=0.5, zorder=2)
        ax.scatter(
            x,
            y,
            s=[4 + 46 * b["count"] / largest for b in bins],
            color=style.AGENT,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        moves = "move" if int(t) == 1 else "moves"
        style.panel(ax, "abcdefgh"[k], f"after {t} {moves}\nECE {report['ece']:.2f}")
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        style.grid(ax, "both")
    axes[0].set_xlim(0, 1.02)
    axes[0].set_ylim(-0.02, 1.04)
    axes[0].set_ylabel("empirical accuracy")
    fig.supxlabel("posterior confidence in the top type", fontsize=style.LABEL_SIZE)
    sizes = sorted({1, max(1, largest // 4), largest})
    handles = [
        style.handle(
            style.AGENT,
            f"{n} game{'s' if n != 1 else ''} in bin",
            ls="none",
            ms=float(np.sqrt(4 + 46 * n / largest)),
        )
        for n in sizes
    ]
    handles.append(style.handle(style.GREY, "perfect calibration", marker="", lw=0.7, ls="--"))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles))
    fig.get_layout_engine().set(wspace=0.05)
    return [style.save(fig, out, "e10_reliability")]


def habit_recovery(results: dict[str, Any], out: Path) -> list[Path]:
    data = _e10(results)
    if data is None:
        return []
    rows = data["habit_recovery"]
    fig, ax = style.subplots(width=style.NARROW_WIDTH, height=2.2)
    n = [r["games"] for r in rows]
    series = (
        ("tv_posterior_mean", style.AGENT, "o", "-", "Dirichlet posterior mean"),
        ("tv_empirical", style.REFERENCE, "s", "--", "empirical frequency"),
    )
    for key, colour, marker, ls, label in series:
        ax.plot(n, [r[key] for r in rows], marker=marker, ls=ls, color=colour, label=label)
    ax.set_xscale("log")
    ax.set_xticks(n, [f"{v:,}" for v in n])
    ax.minorticks_off()
    ax.set_xlabel("games in the corpus (log scale)")
    ax.set_ylabel("total-variation distance\nto the true habit")
    ax.set_ylim(0, max(max(r["tv_empirical"], r["tv_posterior_mean"]) for r in rows) * 1.1)
    style.grid(ax, "y")
    ax.legend(loc="upper right")
    return [style.save(fig, out, "e10_habit_recovery")]


FIGURES = [
    Figure(
        "e10_beta_recovery",
        "Opponent precision recovered by maximum likelihood with "
        "game-level bootstrap intervals (E10).",
        beta_recovery,
    ),
    Figure(
        "e10_reliability",
        "Reliability of the opponent-type posterior by number of observed opponent moves (E10).",
        reliability,
    ),
    Figure(
        "e10_habit_recovery",
        "Opening-habit recovery by the Dirichlet posterior (E10).",
        habit_recovery,
    ),
]
