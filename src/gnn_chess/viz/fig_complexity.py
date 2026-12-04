"""Complexity figures (experiment C1): magnitude ladder, branching, planner cost, estimator."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from gnn_chess.viz import style
from gnn_chess.viz.figures import Figure

MEASURED = style.AGENT
LITERATURE = style.REFERENCE
AVOIDED = style.INK  # drawn hollow and hatched: dense tensors that are never built
_POWER = re.compile(r"(\d+)\^(\d+)")


def _c1(results: dict[str, Any]) -> dict[str, Any] | None:
    entry = results.get("experiments", {}).get("C1")
    return None if entry is None else entry["result"]


def _math(label: str) -> str:
    """``10^44`` -> mathtext superscript."""
    return _POWER.sub(lambda m: rf"${m.group(1)}^{{{m.group(2)}}}$", label)


def _ladder(results: dict[str, Any], out: Path) -> list[Path]:
    c1 = _c1(results)
    if c1 is None:
        return []
    models = {k: v["exact"] for k, v in c1["models"].items()}
    exact = c1["exact"]
    agent_b = c1["chess"]["agent_self_play"]["mean_branching"]
    items: list[tuple[str, float, str]] = [
        (
            "Hexapawn reachable positions (enumerated)",
            math.log10(exact["hexapawn"]["reachable_positions"]),
            MEASURED,
        ),
    ]
    for material in ("KQK", "KRK", "KPK"):
        items.append(
            (
                f"{material} canonical positions (solved)",
                math.log10(exact["endgames"][material]["canonical_positions"]),
                MEASURED,
            )
        )
    items += [
        (
            "Kriegspiel KR vs K joint state (exact belief)",
            models["kriegspiel_krk_m9"]["hidden_state_log10"],
            MEASURED,
        ),
        (
            "KPK dense B (declared; sidecar stores the table)",
            models["endgame_kpk_m2"]["largest_tensor_log10_entries"],
            AVOIDED,
        ),
        (
            "Gardner minichess square-factor states",
            models["minichess_gardner_m1"]["hidden_state_log10"],
            MEASURED,
        ),
    ]
    for ref in c1["references"]:
        colour = MEASURED if ref["bib"] == "computed" else LITERATURE
        items.append((_math(ref["label"]), ref["log10"], colour))
    items += [
        (
            "Full-board factor state space (declared)",
            models["full_board_m5"]["hidden_state_log10"],
            MEASURED,
        ),
        (
            f"Game tree, measured self-play b = {agent_b:.1f} over 80 plies",
            80 * math.log10(agent_b),
            MEASURED,
        ),
        (
            "Full-board dense B (avoided by the rules oracle)",
            models["full_board_m5"]["dense_transition_log10_entries"],
            AVOIDED,
        ),
    ]
    items.sort(key=lambda item: item[1])
    fig, ax = style.subplots(height=0.2 * len(items) + 0.75)
    y = np.arange(len(items))
    for i, (_, value, colour) in enumerate(items):
        avoided = colour == AVOIDED
        ax.barh(
            i,
            value,
            height=0.66,
            color="white" if avoided else colour,
            edgecolor=colour,
            hatch="//////" if avoided else None,
            linewidth=0.7 if avoided else 0,
        )
        ax.text(value + 1.2, i, f"$10^{{{value:.1f}}}$", va="center", fontsize=style.LABEL_SIZE)
    ax.set_yticks(y, [label for label, _, _ in items])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.set_xlabel("count (states, positions, tensor entries or game-tree leaves), log scale")
    ax.set_xlim(0, max(v for _, v, _ in items) * 1.1)
    ax.xaxis.set_major_formatter(style.power_of_ten_formatter())
    style.grid(ax, "x")
    ax.legend(
        handles=[
            style.patch(MEASURED, "measured or computed here"),
            style.patch(LITERATURE, "cited (manuscript/references.bib)"),
            style.patch(
                "white",
                "dense tensor the representation avoids",
                edgecolor=AVOIDED,
                hatch="//////",
                linewidth=0.7,
            ),
        ],
        loc="lower right",
    )
    return [style.save(fig, out, "complexity_ladder.png")]


def _branching(results: dict[str, Any], out: Path) -> list[Path]:
    c1 = _c1(results)
    if c1 is None:
        return []
    chess = c1["chess"]
    fig, (left, right) = style.subplots(1, 2, height=2.2)
    ours = np.asarray(chess["random_oracle"]["histogram"], dtype=float)
    x = np.arange(ours.size)
    left.bar(
        x,
        ours / ours.sum(),
        width=1.0,
        color=style.tint(LITERATURE, 0.45),
        linewidth=0,
        label=f"random play, rules oracle (mean {chess['random_oracle']['mean_branching']:.1f})",
    )
    reference = chess.get("random_python_chess")
    if reference and reference.get("histogram"):
        ref = np.asarray(reference["histogram"], dtype=float)
        left.step(
            np.arange(ref.size),
            ref / ref.sum(),
            where="mid",
            color=style.INK,
            lw=0.7,
            label="same games, python-chess",
        )
    agent = np.asarray(chess["agent_self_play"]["histogram"], dtype=float)
    if agent.sum():
        left.step(
            np.arange(agent.size),
            agent / agent.sum(),
            where="mid",
            color=MEASURED,
            lw=1.1,
            label=f"GNN self-play (mean {chess['agent_self_play']['mean_branching']:.1f})",
        )
    left.set_xlabel("legal moves in the position")
    left.set_ylabel("share of positions")
    left.set_xlim(0, ours.size)
    top = left.get_ylim()[1]
    left.set_ylim(0, top * 1.5)
    left.legend(loc="upper right")
    style.grid(left, "y")
    lengths = chess["random_oracle"]["game_lengths"]
    right.hist(lengths, bins=20, color=style.tint(LITERATURE, 0.45), edgecolor="white", lw=0.3)
    right.set_xlabel("random-game length (plies; ends by rule or at the cap)")
    right.set_ylabel("games")
    style.grid(right, "y")
    style.panel(left, "a", "branching factor")
    style.panel(right, "b", "game length, random play")
    return [style.save(fig, out, "complexity_branching.png")]


def _planner(results: dict[str, Any], out: Path) -> list[Path]:
    c1 = _c1(results)
    if c1 is None:
        return []
    from gnn_chess.complexity.planner_cost import analytic_evaluations

    rows = c1["planner"]
    fig, ax = style.subplots(width=style.NARROW_WIDTH, height=2.4)
    b = float(rows[0]["mean_root_branching"])
    beam_sets = sorted({(r["beam"], r["reply_beam"]) for r in rows}, reverse=True)
    for k, beams in enumerate(beam_sets):
        sel = sorted(
            (r for r in rows if (r["beam"], r["reply_beam"]) == beams), key=lambda r: r["horizon"]
        )
        dx = (k - (len(beam_sets) - 1) / 2) * 0.08
        grid = np.arange(1, max(r["horizon"] for r in sel) + 1)
        ax.plot(
            grid,
            [analytic_evaluations(b, int(g), beams[0], beams[1]) for g in grid],
            ls=(0, (3, 1.5)),
            lw=0.8,
            color=style.MODEL,
            zorder=2,
        )
        for j, r in enumerate(sel):
            style.point_interval(
                ax,
                r["horizon"] + dx,
                r["mean_evaluations"],
                r["min_evaluations"],
                r["max_evaluations"],
                MEASURED,
                marker="o" if k == 0 else "s",
                filled=k == 0,
                label=f"measured, beams {beams[0]}/{beams[1]}" if j == 0 else None,
            )
    ax.plot([], [], ls=(0, (3, 1.5)), lw=0.8, color=style.MODEL, label=f"analytic, b = {b:.1f}")
    ax.set_yscale("log")
    ax.set_xlabel("planning horizon (plies)")
    ax.set_ylabel("positions evaluated per decision")
    ax.set_xticks(range(1, 5))
    style.grid(ax, "y")
    ax.legend(loc="lower right")
    return [style.save(fig, out, "complexity_planner.png")]


def _estimator(results: dict[str, Any], out: Path) -> list[Path]:
    c1 = _c1(results)
    if c1 is None:
        return []
    names = sorted(c1["models"])
    gnn = []
    dense = []
    stored = []
    for name in names:
        entry = c1["models"][name]
        est = entry["gnn_estimator"]
        exact = entry["exact"]
        gnn.append(
            math.log10(est["memory_kb"] * 1024) if est.get("ok") and est["memory_kb"] else np.nan
        )
        dense.append(exact["declared_dense_log10_entries"] + math.log10(8))
        stored.append(math.log10(max(exact["inline_values"] * 8 + exact["sidecar_bytes"], 1)))
    fig, ax = style.subplots(height=0.17 * len(names) + 0.8)
    y = np.arange(len(names))[::-1]
    ax.scatter(
        dense,
        y,
        marker="s",
        s=34,
        facecolor="white",
        edgecolor=AVOIDED,
        linewidth=0.8,
        zorder=3,
        label="exact dense size of the declared tensors",
    )
    ax.scatter(
        gnn,
        y,
        marker="o",
        s=16,
        color=MEASURED,
        edgecolor="white",
        linewidth=0.4,
        zorder=4,
        label="GNN resource estimator memory",
    )
    ax.scatter(
        stored,
        y,
        marker="|",
        s=70,
        color=style.INK,
        linewidths=1.4,
        zorder=5,
        label="bytes actually stored",
    )
    ax.set_yticks(y, [n.replace("_", " ") for n in names])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlabel("bytes (log scale)")
    ax.xaxis.set_major_formatter(style.power_of_ten_formatter())
    style.grid(ax, "both")
    fig.legend(loc="outside upper center", ncol=3)
    return [style.save(fig, out, "complexity_estimator.png")]


FIGURES = (
    Figure(
        "complexity_ladder",
        "Orders of magnitude of every state space, table, tensor and "
        "game tree, measured, computed or cited (C1).",
        _ladder,
    ),
    Figure(
        "complexity_branching",
        "Branching-factor and game-length distributions; the rules "
        "oracle and python-chess coincide (C1).",
        _branching,
    ),
    Figure(
        "complexity_planner",
        "Positions evaluated per decision against planning horizon, measured and modelled (C1).",
        _planner,
    ),
    Figure(
        "complexity_estimator",
        "The pinned GNN resource estimator next to exact accounting per packaged model (C1).",
        _estimator,
    ),
)
