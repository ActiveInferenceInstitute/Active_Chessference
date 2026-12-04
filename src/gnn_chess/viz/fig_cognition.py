"""Figures for the cognition experiments: E4 metareasoning, E6 probing, E7 plan trace."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from gnn_chess.viz import style
from gnn_chess.viz.figures import Figure

#: E6 agents: with the epistemic term, and the pragmatic-only ablation.
AGENT_COLOURS = {"gnn-epistemic": style.EPISTEMIC, "gnn-pragmatic-only": style.COST}
PLAN_COLOURS = (style.WINE, style.TEAL, style.OLIVE, style.CYAN)


def _result(results: dict[str, Any], key: str) -> dict[str, Any] | None:
    entry = results.get("experiments", {}).get(key)
    return entry["result"] if entry else None


def _bar_labels(ax: Any, bars: Any, fmt: str) -> None:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            (bar.get_x() + bar.get_width() / 2, height),
            textcoords="offset points",
            xytext=(0, 1.5),
            ha="center",
            va="bottom",
            fontsize=style.LABEL_SIZE,
        )


def e04(results: dict[str, Any], out: Path) -> list[Path]:
    r = _result(results, "E4")
    if r is None:
        return []
    policies = ["always_shallow", "efe_query", "always_deep"]
    labels = ["always\nshallow", f"EFE query\n({r['query_rate']:.0%} deep)", "always\ndeep"]
    colours = [style.tint(style.AGENT, 0.6), style.AGENT, style.INK]
    fig, (ax1, ax2) = style.subplots(1, 2, height=2.05)
    bars = ax1.bar(
        labels, [r["agreement_with_deep"][p] for p in policies], color=colours, width=0.6
    )
    _bar_labels(ax1, bars, "{:.2f}")
    ax1.set_ylim(0, 1.1)
    ax1.set_ylabel("agreement with the deep choice")
    bars = ax2.bar(labels, [r["seconds_per_move"][p] for p in policies], color=colours, width=0.6)
    _bar_labels(ax2, bars, "{:.2f} s")
    ax2.set_ylabel("time per move (s)")
    ax2.set_ylim(0, max(r["seconds_per_move"].values()) * 1.15)
    style.panel(ax1, "a", "move quality")
    style.panel(ax2, "b", "cost")
    for ax in (ax1, ax2):
        ax.tick_params(axis="x", length=0)
        style.grid(ax, "y")
    return [style.save(fig, out, "e04_metareasoning")]


def e06(results: dict[str, Any], out: Path) -> list[Path]:
    r = _result(results, "E6")
    if r is None:
        return []
    agents = list(r["agents"])
    types = list(r["agents"][agents[0]]["median_moves_to_identify"])
    colours = [AGENT_COLOURS.get(a, style.SEQUENCE[i]) for i, a in enumerate(agents)]
    fig, (ax1, ax2) = style.subplots(1, 2, height=2.05, width_ratios=[1, 2])
    drops = [r["agents"][a]["mean_entropy_drop_per_opponent_move_nats"] for a in agents]
    bars = ax1.bar(range(len(agents)), drops, color=colours, width=0.6)
    _bar_labels(ax1, bars, "{:.3f}")
    ax1.set_xticks(range(len(agents)), [a.removeprefix("gnn-") for a in agents])
    ax1.set_ylabel("type-entropy drop\nper opponent move (nats)")
    ax1.set_ylim(0, max(drops) * 1.2)
    width = 0.8 / len(agents)
    for i, a in enumerate(agents):
        values = [r["agents"][a]["median_moves_to_identify"][t] for t in types]
        x = np.arange(len(types)) + (i - (len(agents) - 1) / 2) * width
        bars = ax2.bar(x, values, width=width * 0.92, color=colours[i], label=a)
        _bar_labels(ax2, bars, "{:g}")
    ax2.set_xticks(range(len(types)), [f"vs {t}" for t in types])
    ax2.set_ylabel("opponent moves to identify\nthe type (median)")
    ax2.set_ylim(
        0, max(max(r["agents"][a]["median_moves_to_identify"].values()) for a in agents) * 1.2
    )
    style.panel(ax1, "a", "information gained")
    style.panel(ax2, "b", "time to identify the opponent")
    for ax in (ax1, ax2):
        ax.tick_params(axis="x", length=0)
        style.grid(ax, "y")
    fig.legend(
        handles=[style.patch(c, a) for a, c in zip(agents, colours, strict=True)],
        loc="outside upper center",
        ncol=len(agents),
    )
    return [style.save(fig, out, "e06_probing")]


def e07(results: dict[str, Any], out: Path) -> list[Path]:
    r = _result(results, "E7")
    if r is None or not r.get("plan_trace_first_game"):
        return []
    from gnn_chess.generate.cognition import PLANS

    trace = r["plan_trace_first_game"]
    plies = [t["ply"] for t in trace]
    beliefs = list(zip(*[t["plan_belief"] for t in trace], strict=True))
    fig, ax = style.subplots(height=1.75)
    # One stacked bar per plan update, at the ply where it happened: a step
    # area would give the last update no width and hide it.
    gaps = np.diff(plies) if len(plies) > 1 else np.array([4])
    width = 0.7 * float(gaps.min())
    bottom = np.zeros(len(plies))
    for plan, colour, values in zip(PLANS, PLAN_COLOURS, beliefs, strict=False):
        ax.bar(plies, values, bottom=bottom, width=width, color=colour, label=plan, linewidth=0)
        bottom += np.asarray(values)
    ax.set_xlabel("ply of the plan update")
    ax.set_ylabel("level-3 plan belief")
    ax.set_xlim(min(plies) - width, max(plies) + width)
    ax.set_ylim(0, 1)
    ax.set_xticks(plies)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), reverse=True)
    return [style.save(fig, out, "e07_plan_trace")]


FIGURES = (
    Figure("e04_metareasoning", "E4: agreement with the deep choice and time per move.", e04),
    Figure(
        "e06_probing",
        "E6: type-entropy drop and time to identify, with and without the epistemic term.",
        e06,
    ),
    Figure("e07_plan_trace", "E7: level-3 plan belief over the first hierarchical game.", e07),
)
