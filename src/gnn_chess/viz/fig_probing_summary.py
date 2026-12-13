"""Link separation in reply distributions to the paired posterior contrast (E17)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gnn_chess.viz import style
from gnn_chess.viz.fig_cover import PAGE, _save
from gnn_chess.viz.figures import Figure, pyplot

Row = dict[str, Any]


def paired_rows(result: Row) -> list[tuple[Row, Row]]:
    """Join by shrinkage, preserving the declared design and interval endpoints."""
    protocol = result["protocol"]
    levels = protocol["shrinkages"]
    fixed = result["distinguishability"]
    contrasts = [r for r in result["benefits"]["posterior_10"] if r["weight"] == 16]
    by_level = {r["shrinkage"]: r for r in contrasts}
    if (
        levels != [0, 0.5, 0.8, 0.95]
        or [r["shrinkage"] for r in fixed] != levels
        or len(contrasts) != len(levels)
        or set(by_level) != set(levels)
        or protocol["checkpoints"][-1] != 10
    ):
        raise ValueError("Expected the paired E17 grid at the tenth opponent reply")
    pairs = [(row, by_level[row["shrinkage"]]) for row in fixed]
    for row, delta in pairs:
        if (
            row["positions"] != protocol["reference_positions"]
            or delta["games"] != protocol["games_per_cell"]
            or not 0 <= row["js_typed"] <= 0.2
            or not -0.1 <= delta["low"] <= delta["benefit"] <= delta["high"] <= 0.12
        ):
            raise ValueError("Unexpected E17 support or values outside the plot range")
    return pairs


def build(results: Row, out: Path) -> list[Path]:
    """A paired display for the fixed-position and simulation experiments."""
    if "E17" not in results.get("experiments", {}):
        return []
    from matplotlib.lines import Line2D

    rows = paired_rows(results["experiments"]["E17"]["result"])
    fig = pyplot().figure(figsize=(PAGE, PAGE), facecolor="white")
    ink, muted, rule = style.INK, "#414141", "#DDDDDD"
    indigo, green = style.AGENT, style.EPISTEMIC

    def text(
        x: float,
        y: float,
        value: str,
        size: float,
        color: str = ink,
        *,
        bold: bool = False,
        right: bool = False,
    ) -> None:
        fig.text(
            x,
            y,
            value,
            fontsize=size,
            color=color,
            ha="right" if right else "left",
            va="center",
            weight="bold" if bold else "normal",
        )

    def line(x: float, y: float, end: float, color: str = rule, width: float = 1) -> None:
        fig.add_artist(
            Line2D(
                [x, end],
                [y, y],
                transform=fig.transFigure,
                color=color,
                solid_capstyle="butt",
                linewidth=width,
            )
        )

    text(0.035, 0.955, "When do replies reveal a type?", 18, bold=True)
    text(0.965, 0.955, "E17", 12, indigo, bold=True, right=True)
    text(
        0.035,
        0.906,
        "Shrinkage draws the three typed policies toward their common mean weights.",
        9,
        muted,
    )
    line(0.035, 0.874, 0.965)
    text(0.035, 0.825, "a   Separation of reply distributions", 12, indigo, bold=True)
    text(
        0.035,
        0.78,
        f"Mean pairwise Jensen–Shannon divergence on "
        f"{rows[0][0]['positions']} fixed positions, in nats.",
        9,
        muted,
    )
    text(0.035, 0.73, "Shrinkage", 8, muted, bold=True)
    for i, (row, _) in enumerate(rows):
        y = 0.687 - 0.057 * i
        v = row["js_typed"]
        text(0.04, y, f"{row['shrinkage']:g}", 10, bold=True)
        line(0.22, y, 0.79, rule, 10)
        line(0.22, y, 0.22 + 0.57 * v / 0.2, indigo, 10)
        text(0.96, y, f"{v:.5f}", 10, indigo, bold=True, right=True)
    text(0.22, 0.476, "0", 8, muted)
    text(0.79, 0.476, "0.20 nats", 8, muted, right=True)
    line(0.035, 0.446, 0.965)
    text(0.035, 0.402, "b   Change in posterior mass on the true type", 12, green, bold=True)
    text(
        0.035,
        0.36,
        f"After ten replies, weight 16 minus weight 0. Each row pairs {rows[0][1]['games']} games.",
        9,
        muted,
    )
    left, right = 0.22, 0.76

    def position(value: float) -> float:
        return left + (value + 0.1) * (right - left) / 0.22

    for i, (row, delta) in enumerate(rows):
        y = 0.308 - 0.053 * i
        text(0.04, y, f"{row['shrinkage']:g}", 10, bold=True)
        line(left, y, right)
        line(position(delta["low"]), y, position(delta["high"]), green, 2.3)
        fig.add_artist(
            Line2D(
                [position(delta["benefit"])],
                [y],
                transform=fig.transFigure,
                color=green,
                marker="o",
                markersize=7,
                linestyle="none",
                zorder=3,
            )
        )
        text(0.96, y, f"{delta['benefit']:+.3f}", 10, green, bold=True, right=True)
    x = position(0)
    fig.add_artist(
        Line2D([x, x], [0.128, 0.332], transform=fig.transFigure, color=ink, linewidth=0.7)
    )
    for val in (-0.1, 0, 0.1):
        text(position(val) - 0.012, 0.108, f"{val:g}", 8, muted)
    text(0.035, 0.060, "Lines show pointwise 95% paired bootstrap intervals.", 9, bold=True)
    text(
        0.035,
        0.023,
        "Intervals spanning zero leave the sign unresolved. This comparison does not measure wins.",
        8,
        muted,
    )
    return [_save(fig, out, "ga_probing")]


FIGURES = (
    Figure(
        "ga_probing", "Opponent shrinkage, reply separation and paired belief changes (E17).", build
    ),
)
