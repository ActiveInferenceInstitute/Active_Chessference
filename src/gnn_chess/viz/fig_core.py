"""Core figures (SPEC §19): Hexapawn, opponent inference, EFE decompositions, model graph.

Every builder is deterministic: fixed seeds, fixed positions, and PNG metadata
without a software/version stamp. Builders read ``output/results.json`` data
when the relevant experiment is present and otherwise compute what they need.
Colours, sizes and helpers come from :mod:`gnn_chess.viz.style`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from gnn_chess.viz import style
from gnn_chess.viz.figures import Figure, pyplot

SHOWCASE: tuple[tuple[str, str], ...] = (
    ("Start position", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("Queen en prise", "rnb1kbnr/pppp1ppp/8/4p1q1/3P4/2N5/PPP1PPPP/R1BQKBNR w KQkq - 0 3"),
    ("Mate in one", "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"),
)
GLYPHS = ("", "♟", "♞", "♝", "♜", "♛", "♚", "♟", "♞", "♝", "♜", "♛", "♚")
TYPE_COLORS = tuple(style.TYPE_COLOURS.values())
TYPE_LINES = {
    "uniform": (0, (3, 1.2)),
    "materialist": (0, (6, 2)),
    "positional": "-.",
    "tactician": "-",
}
COST, EPISTEMIC, FUTURE = style.COST, style.EPISTEMIC, style.FUTURE
PNG_METADATA = style.PNG_METADATA


def _save(fig: Any, out: Path, name: str) -> Path:
    return style.save(fig, out, name)


def _experiment(results: dict[str, Any], key: str) -> dict[str, Any] | None:
    entry = results.get("experiments", {}).get(key)
    return entry["result"] if isinstance(entry, dict) and "result" in entry else None


def type_colour(name: str, index: int = 0) -> str:
    return style.TYPE_COLOURS.get(name, style.SEQUENCE[index % len(style.SEQUENCE)])


# ------------------------------------------------------------ shared compute


@cache
def showcase_evaluations(fen: str, horizon: int = 2) -> tuple[Any, list[Any]]:
    """The full-board agent's ranked evaluations at a showcase position."""
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.oracle.board import from_fen
    from gnn_chess.oracle.game import Game

    agent = GNNChessAgent.from_model(horizon_plies=horizon)
    position = from_fen(fen)
    return position, agent.evaluate(Game.from_position(position))


@cache
def posterior_trajectories(plies: int = 40, seed: int = 100) -> dict[str, np.ndarray]:
    """Type posterior after each opponent move, one seeded game per true type."""
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.play.agents import TypedOpponent
    from gnn_chess.play.match import play_game

    agent = GNNChessAgent.from_model()
    trajectories: dict[str, np.ndarray] = {}
    for k, name in enumerate(agent.type_names):
        play_game(agent, TypedOpponent(agent.params.types, k, seed=seed), max_plies=plies)
        rows = [agent.params.D_type] + [o.posterior for o in agent.observations]
        trajectories[name] = np.stack(rows)
    return trajectories


def _type_names() -> tuple[str, ...]:
    from gnn_chess.gnn.binding import bind_full_board
    from gnn_chess.models import load

    return bind_full_board(load("full_board_m5")).types.names


# ------------------------------------------------------------- drawing helpers


def ranked_colours(count: int) -> list[str]:
    """Arrow colours for moves ranked by G: the chosen move in the accent, then
    darker steps of the G colour map for higher G."""
    from matplotlib.colors import to_hex

    cmap = pyplot().get_cmap(style.G_CMAP)
    rest = [to_hex(cmap(0.55 + 0.45 * k / max(count - 2, 1))) for k in range(max(count - 1, 0))]
    return [style.ACCENT, *rest][: max(count, 0)]


def draw_board(
    ax: Any,
    position: Any,
    arrows: list[tuple[Any, float]] | None = None,
    *,
    cmap: str = style.G_CMAP,
    vmin: float = 0.0,
    vmax: float = 1.0,
    colours: Sequence[str] | None = None,
    glyph_size: float = 19.0,
    badges: bool = False,
) -> Any:
    """Draw a position; ``arrows`` are ``(move, value)``.

    With ``colours`` (one per arrow) the arrows take those colours, carry a
    rank badge when ``badges`` is set, and no colour scale is returned;
    otherwise they are coloured by value on ``cmap`` and the mappable is
    returned for a colour bar. Longer arrows are drawn first so that collinear
    moves from one square stay visible.
    """
    from matplotlib import patheffects
    from matplotlib.patches import FancyArrowPatch, Rectangle

    plt = pyplot()
    for square in range(64):
        file, rank = square & 7, square >> 3
        light = (file + rank) % 2 == 1
        ax.add_patch(
            Rectangle(
                (file, rank),
                1,
                1,
                color=style.BOARD_LIGHT if light else style.BOARD_DARK,
                linewidth=0,
            )
        )
        code = position.board[square]
        if code:
            white = code <= 6
            text = ax.text(
                file + 0.5,
                rank + 0.47,
                GLYPHS[code],
                ha="center",
                va="center",
                fontsize=glyph_size,
                family="DejaVu Sans",
                color="white" if white else "black",
                zorder=3,
            )
            text.set_path_effects(
                [
                    patheffects.withStroke(
                        linewidth=glyph_size / 12 if white else glyph_size / 32,
                        foreground="black" if white else "white",
                    )
                ]
            )
    coordinate_size = max(4.5, glyph_size * 0.3)
    for file in range(8):
        ax.text(
            file + 0.95,
            0.05,
            "abcdefgh"[file],
            fontsize=coordinate_size,
            ha="right",
            va="bottom",
            color=style.BOARD_DARK if file % 2 else style.BOARD_LIGHT,
            zorder=4,
        )
    for rank in range(8):
        ax.text(
            0.05,
            rank + 0.95,
            str(rank + 1),
            fontsize=coordinate_size,
            ha="left",
            va="top",
            color=style.BOARD_DARK if rank % 2 else style.BOARD_LIGHT,
            zorder=4,
        )
    mappable = None
    if arrows:
        if colours is None:
            colormap = plt.get_cmap(cmap)
            span = vmax - vmin if vmax > vmin else 1.0
            palette = [colormap((value - vmin) / span) for _, value in arrows]
        else:
            palette = list(colours)
        width = glyph_size * 0.17
        order = sorted(range(len(arrows)), key=lambda i: (-_length(arrows[i][0]), -i))
        for layer, i in enumerate(order):
            move = arrows[i][0]
            start = ((move.from_square & 7) + 0.5, (move.from_square >> 3) + 0.5)
            end = ((move.to_square & 7) + 0.5, (move.to_square >> 3) + 0.5)
            arrow = FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=glyph_size * 0.62,
                linewidth=width,
                color=palette[i],
                zorder=5 + 0.01 * layer,
                shrinkA=glyph_size * 0.15,
                shrinkB=glyph_size * 0.3,
            )
            arrow.set_path_effects(
                [
                    patheffects.Stroke(linewidth=width + 1.4, foreground="white"),
                    patheffects.Normal(),
                ]
            )
            ax.add_patch(arrow)
            if badges and colours is not None:
                # Just behind the head, so collinear moves keep their badges apart.
                t = max(0.5, 1 - 0.68 / _length(move))
                bx, by = start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1])
                ax.text(
                    bx,
                    by,
                    str(i + 1),
                    ha="center",
                    va="center",
                    fontsize=max(5.0, glyph_size * 0.3),
                    fontweight="bold",
                    color="white" if i else style.INK,
                    zorder=7 + 0.01 * layer,
                    bbox={
                        "boxstyle": "circle,pad=0.18",
                        "facecolor": palette[i],
                        "edgecolor": "white",
                        "linewidth": 0.6,
                    },
                )
        if colours is None:
            from matplotlib.cm import ScalarMappable
            from matplotlib.colors import Normalize

            mappable = ScalarMappable(norm=Normalize(vmin, vmax), cmap=plt.get_cmap(cmap))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.axis("off")
    return mappable


def _length(move: Any) -> float:
    df = (move.to_square & 7) - (move.from_square & 7)
    dr = (move.to_square >> 3) - (move.from_square >> 3)
    return float(np.hypot(df, dr))


def efe_handles(include_future: bool = False, *, short: bool = False) -> list[Any]:
    """Legend handles for :func:`delta_bars`."""
    from matplotlib.lines import Line2D

    handles = [
        style.patch(COST, "Δ cost" if short else "Δ expected cost"),
        style.patch(EPISTEMIC, "−Δ epistemic" if short else "− Δ epistemic value"),
    ]
    if include_future:
        handles.append(style.patch(FUTURE, "Δ future"))
    handles.append(
        Line2D([], [], color=style.INK, marker="|", ms=8, mew=1.4, ls="none", label="ΔG")
    )
    return handles


def delta_bars(ax: Any, position: Any, evaluations: list[Any], top: int = 8) -> bool:
    """Differences from the chosen move: Δcost, −Δepistemic, Δfuture and ΔG ticks.

    The chosen move (first row) is labelled in the accent colour. Returns
    whether a Δ future bar was drawn (for the legend).
    """
    from gnn_chess.oracle.notation import san

    rows = evaluations[:top]
    base = rows[0].efe
    labels = [san(position, r.move) for r in rows]
    y = np.arange(len(rows))[::-1].astype(float)
    d_cost = np.array([r.efe.expected_cost - base.expected_cost for r in rows])
    d_epi = np.array([-(r.efe.epistemic - base.epistemic) for r in rows])
    d_fut = np.array([r.efe.future - base.future for r in rows])
    d_g = np.array([r.G - rows[0].G for r in rows])
    series = [(d_cost, COST), (d_epi, EPISTEMIC)]
    has_future = bool(np.any(np.abs(d_fut) > 1e-12))
    if has_future:
        series.append((d_fut, FUTURE))
    height = 0.72 / len(series)
    for k, (values, colour) in enumerate(series):
        offset = 0.36 - height * (k + 0.5)
        ax.barh(y + offset, values, height=height * 0.92, color=colour, linewidth=0)
    ax.vlines(d_g, y - 0.42, y + 0.42, color=style.INK, linewidth=1.3, zorder=4)
    ax.axvline(0, color="#555555", linewidth=0.6, zorder=3)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    chosen = ax.get_yticklabels()[0]
    chosen.set_color("#A01010")
    chosen.set_fontweight("bold")
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.spines["left"].set_visible(False)
    style.grid(ax, "x")
    ax.set_xlabel(f"difference from {labels[0]} (nats)")
    return has_future


# ------------------------------------------------------------------- builders


def build_hexapawn_results(results: dict[str, Any], out: Path) -> list[Path]:
    data = _experiment(results, "E1")
    if data is None:
        from gnn_chess.experiments.e01_hexapawn import run

        data = run(True)
    fig, ax = style.subplots(width=style.NARROW_WIDTH, height=2.2)
    sides = (("black", "agent plays Black"), ("white", "agent plays White"))
    opponents = (("uniform", style.REFERENCE), ("perfect", style.INK))
    width = 0.36
    for j, (opponent, colour) in enumerate(opponents):
        for i, (side, _) in enumerate(sides):
            key = f"{side}_vs_{opponent}"
            if key not in data:
                continue
            wins, games = data[key]["wins"], data[key]["games"]
            x = i + (j - 0.5) * (width + 0.04)
            ax.bar(
                x,
                wins / games,
                width=width,
                color=colour,
                edgecolor=colour,
                linewidth=0.8,
                label=f"vs {opponent} opponent" if i == 0 else None,
            )
            ax.text(
                x, wins / games + 0.03, f"{wins}/{games}", ha="center", va="bottom", fontsize=6.5
            )
    ax.set_xticks(range(len(sides)), [label for _, label in sides])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(sides) - 0.4)
    ax.set_ylim(0, 1.18)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("win rate of the GNN agent")
    style.grid(ax, "y")
    fig.legend(loc="outside upper center", ncol=2)
    return [_save(fig, out, "hexapawn_results")]


def build_opponent_posteriors(results: dict[str, Any], out: Path) -> list[Path]:
    trajectories = posterior_trajectories()
    names = list(trajectories)
    fig, axes = style.subplots(1, len(names), height=2.05, sharey=True, sharex=True)
    axes = np.atleast_1d(axes)
    longest = max(len(s) for s in trajectories.values()) - 1
    for k_ax, (ax, true_name) in enumerate(zip(axes, names, strict=True)):
        series = trajectories[true_name]
        steps = np.arange(len(series))
        ax.axhline(1 / len(names), color=style.GREY, lw=0.6, ls=":", zorder=1)
        for k, name in enumerate(names):
            true = name == true_name
            ax.plot(
                steps,
                series[:, k],
                color=type_colour(name, k),
                lw=1.8 if true else 0.9,
                ls=TYPE_LINES.get(name, "-"),
                zorder=3 if true else 2,
                solid_capstyle="round",
            )
        style.panel(ax, "abcdefgh"[k_ax], f"true type: {true_name}")
        style.grid(ax, "y")
    fig.supxlabel("Opponent moves observed", fontsize=style.RC["axes.labelsize"])
    axes[0].set_ylabel("posterior q(type)")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    axes[0].set_xlim(0, longest)
    from matplotlib.ticker import MaxNLocator

    axes[0].xaxis.set_major_locator(MaxNLocator(5, integer=True))
    handles = [
        style.handle(type_colour(n, k), n, marker="", lw=1.4, ls=TYPE_LINES.get(n, "-"))
        for k, n in enumerate(names)
    ]
    handles.append(
        style.handle(style.GREY, "prior (uniform over types)", marker="", lw=0.8, ls=":")
    )
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles))
    fig.get_layout_engine().set(wspace=0.06)
    return [_save(fig, out, "opponent_posteriors")]


def build_efe_decomposition(results: dict[str, Any], out: Path) -> list[Path]:
    fig, axes = style.subplots(1, len(SHOWCASE), height=2.5)
    future = False
    for k, (ax, (title, fen)) in enumerate(zip(np.atleast_1d(axes), SHOWCASE, strict=True)):
        position, evaluations = showcase_evaluations(fen)
        future |= delta_bars(ax, position, evaluations)
        style.panel(ax, "abc"[k], title)
    fig.legend(handles=efe_handles(future), loc="outside upper center", ncol=4)
    return [_save(fig, out, "efe_decomposition")]


def _move_list(ax: Any, position: Any, top: list[Any], colours: Sequence[str]) -> None:
    """A ranked list beside a board: badge, SAN and G of each drawn move."""
    from gnn_chess.oracle.notation import san

    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    step = 0.115
    y0 = 0.86
    ax.text(0.02, y0 + 0.11, "move", fontsize=style.LABEL_SIZE, color="#555555", va="center")
    ax.text(
        0.98,
        y0 + 0.11,
        "G (nats)",
        fontsize=style.LABEL_SIZE,
        color="#555555",
        va="center",
        ha="right",
    )
    for i, (evaluation, colour) in enumerate(zip(top, colours, strict=True)):
        y = y0 - i * step
        ax.text(
            0.08,
            y,
            str(i + 1),
            ha="center",
            va="center",
            fontsize=style.LABEL_SIZE,
            fontweight="bold",
            color="white" if i else style.INK,
            bbox={"boxstyle": "circle,pad=0.2", "facecolor": colour, "edgecolor": "none"},
        )
        ax.text(
            0.2,
            y,
            san(position, evaluation.move),
            va="center",
            fontsize=style.LABEL_SIZE,
            fontweight="bold" if i == 0 else "normal",
        )
        ax.text(0.98, y, f"{evaluation.G:.2f}", va="center", ha="right", fontsize=style.LABEL_SIZE)
    ax.text(
        0.02,
        y0 - 5 * step - 0.02,
        "1 = chosen",
        fontsize=style.LABEL_SIZE,
        color="#555555",
        va="top",
    )


def build_board_arrows(results: dict[str, Any], out: Path) -> list[Path]:
    fig = style.figure(height=2.6)
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 0.42, 1, 0.42])
    for k, (title, fen) in enumerate(SHOWCASE[1:]):
        position, evaluations = showcase_evaluations(fen)
        top = evaluations[:5]
        colours = ranked_colours(len(top))
        ax = fig.add_subplot(grid[2 * k])
        draw_board(
            ax,
            position,
            [(e.move, e.G) for e in top],
            colours=colours,
            glyph_size=15,
            badges=True,
        )
        style.panel(ax, "ab"[k], f"{title}: five lowest-G moves")
        _move_list(fig.add_subplot(grid[2 * k + 1]), position, top, colours)
    return [_save(fig, out, "board_arrows")]


def build_hexapawn_policy(results: dict[str, Any], out: Path) -> list[Path]:
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle

    from gnn_chess.aif.agent import HexapawnAgent
    from gnn_chess.variants import hexapawn as hx

    agent = HexapawnAgent.from_model(hx.BLACK)
    model, plan = agent.model, agent.plan
    n = len(model.states)
    table = np.where(model.legal_mask[:n], plan.G[0, :n, :], np.nan)
    best = np.array([plan.best(0, i) for i in range(n)])
    keys = [s.key() for s in model.states]
    slots = model.num_actions
    plt = pyplot()
    cmap = plt.get_cmap(style.G_CMAP)
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("g", cmap(np.linspace(0.12, 1.0, 256)))
    norm = Normalize(float(np.nanmin(table)), float(np.nanmax(table)))
    half = (n + 1) // 2
    fig, axes = style.subplots(1, 2, height=3.45)
    image = None
    for ax, rows in zip(axes, (np.arange(half), np.arange(half, n)), strict=True):
        ax.add_patch(
            Rectangle(
                (-0.5, -0.5),
                slots,
                len(rows),
                facecolor="white",
                edgecolor=style.LIGHT_GREY,
                hatch="/////",
                linewidth=0,
                zorder=0,
            )
        )
        image = ax.imshow(table[rows], aspect="auto", cmap=cmap, norm=norm, zorder=1)
        ax.plot(
            best[rows],
            np.arange(len(rows)),
            "o",
            ms=4,
            mfc=style.ACCENT,
            mec=style.INK,
            mew=0.5,
            ls="none",
            zorder=3,
        )
        ax.set_xticks(np.arange(slots + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(rows) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(axis="both", length=0)
        ax.set_yticks(np.arange(len(rows)), [keys[i] for i in rows], family="monospace")
        ax.set_xticks(range(slots), [str(s) for s in range(slots)])
        ax.set_xlabel("legal-move slot")
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_xlim(-0.5, slots - 0.5)
        ax.set_ylim(len(rows) - 0.5, -0.5)
    fig.colorbar(image, ax=axes, label="G at the first step (nats)", shrink=0.8, aspect=30)
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [],
            [],
            marker="o",
            ms=4,
            mfc=style.ACCENT,
            mec=style.INK,
            mew=0.5,
            ls="none",
            label="chosen slot",
        ),
        style.patch("white", "illegal slot", edgecolor=style.GREY, hatch="/////", linewidth=0.3),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
    return [_save(fig, out, "hexapawn_policy")]


_GROUPS = (
    (re.compile(r"^s_f([0-9]|[1-5][0-9]|6[0-3])$"), "s_f0..63\n64 squares × 13"),
    (re.compile(r"^o_m([0-9]|[1-5][0-9]|6[0-3])$"), "o_m0..63\nsquare observations"),
    (re.compile(r"^s_f6[4-7]$"), "s_f64..67\nside, castling,\ne.p., clock"),
    (re.compile(r"^o_m6[4-7]$"), "o_m64..67\naux observations"),
    (re.compile(r"^A_m6[4-7]$"), "A_m64..67"),
)
_LABELS = {
    "s_f68": "s_f68\nopponent type",
    "s_f69": "s_f69\noutcome",
    "o_m68": "o_m68\nopponent move",
    "o_m69": "o_m69\nresult",
    "o_m70": "o_m70\neval readout",
    "u_c0": "u_c0\nmove",
    "B_board": "B_board\nrules oracle",
    "A_sq": "A_sq\ntied, 13×13",
}
_COLUMN_STYLE = (
    ("parameters\n& priors", style.SAND),
    ("likelihoods\n& transitions", style.CYAN),
    ("hidden\nfactors", style.TEAL),
    ("observations", style.ROSE),
    ("policy", style.PURPLE),
)


def _group(name: str) -> str:
    for pattern, label in _GROUPS:
        if pattern.match(name):
            return label
    return _LABELS.get(name, name)


def _column(name: str) -> int:
    if name.startswith("s_"):
        return 2
    if name.startswith("o_"):
        return 3
    if name.startswith(("A_", "B_")):
        return 1
    if name in ("G", "u_c0", "t", "E", "gamma"):
        return 4
    return 0


def build_factor_graph(results: dict[str, Any], out: Path) -> list[Path]:
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    from gnn_chess.models import load

    spec = load("full_board_m5")
    dimensions = spec.dimension_names()
    nodes: dict[str, int] = {}
    for name in spec.variables:
        if name in dimensions:
            continue
        label = _group(name)
        nodes.setdefault(label, _column(name))
    edges: dict[tuple[str, str], tuple[int, str]] = {}
    for source, kind, target in spec.connections:
        a, b = _group(source), _group(target)
        if a == b:
            continue
        count, _ = edges.get((a, b), (0, kind))
        edges[(a, b)] = (count + 1, kind)
    columns: dict[int, list[str]] = {}
    for label, column in sorted(nodes.items(), key=lambda kv: (kv[1], kv[0])):
        columns.setdefault(column, []).append(label)
    neighbours: dict[str, set[str]] = {label: set() for label in nodes}
    for a, b in edges:
        neighbours[a].add(b)
        neighbours[b].add(a)
    pitch, spacing = 3.0, 1.0

    def place() -> dict[str, tuple[float, float]]:
        return {
            label: (column * pitch, -(i - (len(labels) - 1) / 2) * spacing)
            for column, labels in columns.items()
            for i, label in enumerate(labels)
        }

    xy = place()
    # Barycentric sweeps: order each column by the mean height of its neighbours.
    for column in (1, 2, 3, 4, 0, 1, 2, 3, 4, 2):
        if column not in columns:
            continue
        columns[column].sort(
            key=lambda label: (
                -float(np.mean([xy[n][1] for n in neighbours[label]]))
                if neighbours[label]
                else 0.0,
                label,
            )
        )
        xy = place()
    fig, ax = style.subplots(height=4.6)
    box_w, box_h = 2.3, 0.74
    boxes: dict[str, Any] = {}
    for label, (x, y) in xy.items():
        colour = _COLUMN_STYLE[nodes[label]][1]
        box = FancyBboxPatch(
            (x - box_w / 2, y - box_h / 2),
            box_w,
            box_h,
            boxstyle="round,pad=0,rounding_size=0.12",
            facecolor=style.tint(colour, 0.72),
            edgecolor=colour,
            linewidth=0.7,
            zorder=3,
        )
        ax.add_patch(box)
        boxes[label] = box
        name, _, description = label.partition("\n")
        lines = description.count("\n") + 1 if description else 0
        if description:
            ax.text(
                x,
                y + 0.12 * lines,
                name,
                ha="center",
                va="center",
                fontsize=style.LABEL_SIZE,
                family="monospace",
                fontweight="bold",
                color=style.INK,
                zorder=4,
            )
            ax.text(
                x,
                y - 0.1 - 0.02 * (lines - 1),
                description,
                ha="center",
                va="center",
                fontsize=style.LABEL_SIZE,
                color="#333333",
                linespacing=1.05,
                zorder=4,
            )
        else:
            ax.text(
                x,
                y,
                name,
                ha="center",
                va="center",
                fontsize=style.LABEL_SIZE,
                family="monospace",
                fontweight="bold",
                color=style.INK,
                zorder=4,
            )
    for (a, b), (count, kind) in sorted(edges.items()):
        ax.add_patch(
            FancyArrowPatch(
                xy[a],
                xy[b],
                patchA=boxes[a],
                patchB=boxes[b],
                arrowstyle="-|>" if kind == "directed" else "-",
                mutation_scale=6,
                linewidth=0.45 + 0.3 * np.log1p(count),
                color="#7d7d7d",
                alpha=0.6,
                shrinkA=1,
                shrinkB=1,
                connectionstyle="arc3,rad=0.04",
                zorder=2,
            )
        )
    top = max(y for _, y in xy.values()) + 1.0
    for column, (title, colour) in enumerate(_COLUMN_STYLE):
        if column in columns:
            ax.text(
                column * pitch,
                top,
                title,
                ha="center",
                va="center",
                fontsize=style.LABEL_SIZE,
                fontweight="bold",
                linespacing=1.0,
                color=style.INK,
            )
            ax.plot(
                [column * pitch - box_w / 2, column * pitch + box_w / 2],
                [top - 0.42, top - 0.42],
                color=colour,
                lw=2.0,
                solid_capstyle="butt",
            )
    low = min(y for _, y in xy.values()) - 0.6
    ax.text(
        -box_w / 2,
        low - 0.05,
        f"full_board_m5.gnn.md: {len(spec.variables)} variables, {len(spec.connections)} "
        "connections.\nThe 64 square factors and their observations are grouped;\nline width "
        "grows with the number of merged edges.",
        ha="left",
        va="top",
        fontsize=style.LABEL_SIZE,
        color="#555555",
    )
    ax.set_xlim(-box_w / 2 - 0.1, 4 * pitch + box_w / 2 + 0.1)
    ax.set_ylim(low - 1.1, top + 0.45)
    ax.axis("off")
    return [_save(fig, out, "factor_graph")]


def build_graphical_abstract(results: dict[str, Any], out: Path) -> list[Path]:
    fig = style.figure(height=2.75)
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.12, 1.12])
    _, fen = SHOWCASE[1]
    position, evaluations = showcase_evaluations(fen)
    top = evaluations[:5]
    ax_board = fig.add_subplot(grid[0])
    draw_board(
        ax_board,
        position,
        [(e.move, e.G) for e in top],
        colours=ranked_colours(len(top)),
        glyph_size=13,
        badges=True,
    )
    ax_board.set_title("1  Rules oracle + GNN\nFive ranked moves (1 chosen)", loc="left")
    ax_bars = fig.add_subplot(grid[1])
    future = delta_bars(ax_bars, position, evaluations, top=6)
    ax_bars.set_title("2  Expected free energy,\ndecomposed per move", loc="left")
    # Headroom above the chosen move holds the legend clear of the bars.
    ax_bars.set_ylim(-0.6, 6.5)
    ax_bars.legend(
        handles=efe_handles(future, short=True),
        loc="upper center",
        ncol=4,
        columnspacing=0.9,
        handlelength=1.3,
    )
    ax_post = fig.add_subplot(grid[2])
    trajectories = posterior_trajectories()
    names = list(trajectories)
    # One seeded game per true type; plot the posterior mass on the TRUE type, so a
    # game that ends before its type separates (the materialist here) stays visible.
    ax_post.axhline(1 / len(names), color=style.GREY, linewidth=0.6, linestyle=":")
    for k, name in enumerate(names):
        series = trajectories[name]
        ax_post.plot(
            np.arange(len(series)),
            series[:, k],
            color=type_colour(name, k),
            linewidth=1.6,
            ls=TYPE_LINES.get(name, "-"),
            label=name,
        )
    ax_post.set_ylim(-0.02, 1.02)
    ax_post.set_xlabel("opponent moves observed")
    ax_post.set_ylabel("q(true type)")
    style.grid(ax_post, "y")
    ax_post.legend(title="true type", loc="center right")
    ax_post.set_title(
        "3  Bayesian opponent inference:\nq(true type), one game per type", loc="left"
    )
    return [_save(fig, out, "graphical_abstract")]


FIGURES: tuple[Figure, ...] = (
    Figure(
        "hexapawn_results",
        "Hexapawn exact agents (M0): win rates against uniform and perfect opponents (E1).",
        build_hexapawn_results,
    ),
    Figure(
        "opponent_posteriors",
        "Opponent-type posterior after each observed move, one seeded "
        "40-ply game against each synthetic type (M6).",
        build_opponent_posteriors,
    ),
    Figure(
        "efe_decomposition",
        "EFE decomposition of the top eight moves in three showcase "
        "positions, as differences from the chosen move.",
        build_efe_decomposition,
    ),
    Figure(
        "board_arrows",
        "The five lowest-G moves drawn on the board, ranked by G, "
        "with the chosen move in bright red.",
        build_board_arrows,
    ),
    Figure(
        "hexapawn_policy",
        "Exact Hexapawn policy: G for every Black decision state and "
        "legal-move slot at the first step.",
        build_hexapawn_policy,
    ),
    Figure(
        "factor_graph",
        "The full-board GNN document's variables and connections, with the "
        "64 square factors grouped.",
        build_factor_graph,
    ),
    Figure(
        "graphical_abstract",
        "Graphical abstract: oracle-constrained candidates, EFE "
        "decomposition and Bayesian opponent inference.",
        build_graphical_abstract,
    ),
)
