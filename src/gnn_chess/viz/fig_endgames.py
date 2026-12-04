"""Endgame figures: tablebase distance-to-mate distributions and E3 regret."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from gnn_chess.viz import style
from gnn_chess.viz.figures import Figure


def _dtm_histograms(results: dict[str, Any], out: Path) -> list[Path]:
    from matplotlib.ticker import MaxNLocator

    from gnn_chess.endgames.geometry import HALF
    from gnn_chess.endgames.tablebase import MODELS, read_sidecar
    from gnn_chess.models import load

    fig, axes = style.subplots(1, 3, height=2.0)
    for k, (ax, material) in enumerate(zip(axes, ("KQK", "KRK", "KPK"), strict=True)):
        spec = load(MODELS[material][0])
        arrays = read_sidecar(material, spec.binding("sidecar_sha256"))
        white = (arrays["index"].astype(np.int64) < HALF) & (arrays["wdl"] == 1)
        moves = (arrays["dtm"][white].astype(np.int64) + 1) // 2
        bins = np.arange(0.5, moves.max() + 1.5)
        ax.hist(moves, bins=bins, color=style.tint(style.AGENT, 0.25), edgecolor="white", lw=0.3)
        draws = int(((arrays["index"].astype(np.int64) < HALF) & (arrays["wdl"] == 0)).sum())
        style.panel(ax, "abc"[k], f"{material}\n{int(white.sum()):,} wins, {draws:,} draws")
        ax.set_xlabel("mate in n moves (White to move)")
        ax.set_xlim(0, moves.max() + 1)
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        ax.yaxis.set_major_formatter(lambda v, _pos: f"{v:,.0f}")
        style.grid(ax, "y")
    axes[0].set_ylabel("canonical positions")
    return [style.save(fig, out, "endgame_dtm_histograms")]


def _regret(results: dict[str, Any], out: Path) -> list[Path]:
    entry = results.get("experiments", {}).get("E3")
    if entry is None:
        return []
    rows = entry["result"]["rows"]
    fig, axes = style.subplots(1, 2, height=2.15, sharey=True)
    models = (
        ("tablebase_optimal", style.AGENT, "optimal"),
        ("uniform", style.REFERENCE, "uniform"),
    )
    for k, (ax, material) in enumerate(zip(axes, ("KQK", "KRK"), strict=True)):
        full = [r for r in rows if r["material"] == material]
        gammas = sorted({r["gamma"] for r in full})
        horizons = sorted({r["horizon"] for r in full}, reverse=True)
        series = [(m, h) for m in models for h in horizons]
        width = 0.8 / len(series)
        for s, ((model, colour, label), steps) in enumerate(series):
            values = []
            for gamma in gammas:
                (r,) = [
                    r
                    for r in full
                    if r["defender_model"] == model
                    and r["horizon"] == steps
                    and r["gamma"] == gamma
                ]
                values.append(1 - r["tablebase_optimal"]["wins"] / r["positions"])
            x = np.arange(len(gammas)) + (s - (len(series) - 1) / 2) * width
            half = steps != horizons[0]
            # Zero-height bars keep their edge, so a measured zero stays visible.
            for xi, value in zip(x, values, strict=True):
                if value == 0:
                    ax.text(
                        xi,
                        0.012,
                        "0",
                        ha="center",
                        va="bottom",
                        fontsize=style.LABEL_SIZE,
                        color=colour,
                    )
            ax.bar(
                x,
                values,
                width=width * 0.9,
                color="white" if half else colour,
                edgecolor=colour,
                hatch="//////" if half else None,
                linewidth=0.8,
                label=f"assumes {label} defender, {'half' if half else 'full'} horizon",
            )
        ax.set_xticks(range(len(gammas)), [f"{g:g}" for g in gammas])
        ax.tick_params(axis="x", length=0)
        ax.set_xlabel("precision γ")
        style.panel(
            ax, "ab"[k], f"{material}: horizon {' or '.join(str(h) for h in horizons)} moves"
        )
        style.grid(ax, "y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2)
    axes[0].set_ylabel("share not mated by the\noptimal defender")
    axes[0].set_ylim(0, 1.0)
    return [style.save(fig, out, "endgame_mate_failures")]


FIGURES = (
    Figure(
        "endgame_dtm_histograms",
        "Distance-to-mate distribution of won White-to-move positions (canonical) in the "
        "KQK, KRK and KPK tablebases.",
        _dtm_histograms,
    ),
    Figure(
        "endgame_mate_failures",
        "E3: share of KQK and KRK positions the agent fails to mate against the optimal "
        "defender, by assumed defender model, precision and planning horizon.",
        _regret,
    ),
)
