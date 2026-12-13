"""House style shared by every figure (SPEC §19): palette, semantic colours, sizes, helpers.

Figures target the 7 in text block of a 9 pt document. Analytical labels
default to at least 8.5 pt at native size. Reserve ``NARROW_WIDTH`` for
single panels and add room to dense panels before reducing their type size.

The print edition uses charcoal for the depth family, grey for baselines
and dark red for information gain. Bright red marks a chosen move.
The legacy palette names remain available to individual figure builders.
Use the role constants below for new plots. Numeric scales also drive the
interactive tensor explorer.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

# ------------------------------------------------------------------ palette

INDIGO = "#171717"
CYAN = "#C3C3C3"
TEAL = "#666666"
GREEN = "#A01212"
OLIVE = "#A57575"
SAND = "#EAB8B8"
ROSE = "#464646"
WINE = "#670000"
PURPLE = "#D87777"
GREY = "#8C8C8C"
LIGHT_GREY = "#DDDDDD"
INK = "#222222"
GRID = "#E6E6E6"
ACCENT = "#E61414"
BOARD_LIGHT, BOARD_DARK = "#FFFFFF", "#BDBDBD"

#: Default cycle for series without a semantic colour.
SEQUENCE = (INDIGO, TEAL, ROSE, OLIVE, PURPLE, CYAN, WINE, GREEN, SAND)

# Roles shared by many figures: the GNN agent (and anything measured on it) is
# charcoal; baselines, naive decoders, empirical frequencies and cited values are
# grey; analytic models and fits are drawn dashed in ink.
AGENT = INDIGO
REFERENCE = GREY
MODEL = INK

#: Rating-pool groups (``gnn_chess.rating.players``).
GROUP_COLOURS = {
    "baseline": GREY,
    "typed": SAND,
    "gnn-depth": INDIGO,
    "gnn-grid": CYAN,
    "gnn-family": TEAL,
    "gnn-ablation": WINE,
    "gnn-epistemic": GREEN,
    "gnn-pragmatic": ROSE,
    "gnn-sophistication": PURPLE,
    # E16 depth x dimension cells share their dimension's colour.
    "gnn-depth-epistemic": GREEN,
    "gnn-depth-pragmatic": ROSE,
    "gnn-depth-sophistication": PURPLE,
}
GROUP_LABELS = {
    "baseline": "baselines",
    "typed": "typed opponents",
    "gnn-depth": "depth family",
    "gnn-grid": "horizon × beam grid",
    "gnn-family": "cognition family",
    "gnn-ablation": "ablations",
    "gnn-epistemic": "epistemic weight",
    "gnn-pragmatic": "evaluation preference",
    "gnn-sophistication": "future-choice precision",
    "gnn-depth-epistemic": "epistemic weight × depth",
    "gnn-depth-pragmatic": "evaluation preference × depth",
    "gnn-depth-sophistication": "future-choice precision × depth",
}

#: Generative-model dimensions (E14); each shares its group's colour.
DIMENSION_COLOURS = {
    "depth": INDIGO,
    "epistemic": GREEN,
    "pragmatic": ROSE,
    "sophistication": PURPLE,
    "belief_anticipation": OLIVE,
}

#: Expected-free-energy terms, coloured as the dimension that weights them.
COST, EPISTEMIC, FUTURE = ROSE, GREEN, PURPLE

#: Synthetic opponent types.
TYPE_COLOURS = {
    "uniform": GREY,
    "materialist": OLIVE,
    "positional": TEAL,
    "tactician": WINE,
}

#: Planning horizon 1..4, a light-to-dark ramp of the depth colour.
HORIZON_COLOURS = {1: "#D8D8D8", 2: "#A5A5A5", 3: "#626262", 4: INDIGO}

G_CMAP = "chessference_cost"
PROBABILITY_CMAP = "Greys"
SIGNED_CMAP = "chessference_signed"


def register_colour_maps() -> None:
    """Load the optional plotting dependency only when drawing a figure."""
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap

    for name, stops in (
        (G_CMAP, ("#FFFFFF", "#710000")),
        (SIGNED_CMAP, ("#A01212", "#FFFFFF", "#171717")),
    ):
        if name not in colormaps:
            colormaps.register(LinearSegmentedColormap.from_list(name, stops, N=257))


# ------------------------------------------------------------------- sizes

FULL_WIDTH = 7.0
NARROW_WIDTH = 4.6
LABEL_SIZE = 8.5
PNG_METADATA: dict[str, Any] = {"Software": None}

RC: dict[str, Any] = {
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "savefig.facecolor": "white",
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": LABEL_SIZE,
    "axes.titlesize": 9.5,
    "axes.titlepad": 5,
    "axes.labelsize": 9,
    "axes.labelpad": 2.5,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#444444",
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": False,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "xtick.labelsize": LABEL_SIZE,
    "ytick.labelsize": LABEL_SIZE,
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "patch.linewidth": 0.5,
    "errorbar.capsize": 0,
    "legend.fontsize": LABEL_SIZE,
    "legend.title_fontsize": LABEL_SIZE,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.2,
    "legend.borderaxespad": 0.3,
    "legend.labelspacing": 0.35,
    "figure.titlesize": 10,
    "figure.constrained_layout.w_pad": 0.02,
    "figure.constrained_layout.h_pad": 0.02,
    "figure.constrained_layout.wspace": 0.03,
    "figure.constrained_layout.hspace": 0.03,
    "axes.prop_cycle": f"cycler(color={list(SEQUENCE)!r})",
    "image.interpolation": "nearest",
    "svg.hashsalt": "gnn-chess",
    "pdf.fonttype": 42,
}


# ----------------------------------------------------------------- helpers


def tint(colour: str, amount: float) -> str:
    """Mix ``colour`` with white; ``amount`` 0 keeps it, 1 gives white."""
    from matplotlib.colors import to_hex, to_rgb

    r, g, b = to_rgb(colour)
    return to_hex((r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount))


def subplots(
    nrows: int = 1, ncols: int = 1, *, width: float = FULL_WIDTH, height: float, **kwargs: Any
) -> tuple[Any, Any]:
    """``plt.subplots`` at a house width with the constrained layout engine."""
    from gnn_chess.viz.figures import pyplot

    fig, axes = pyplot().subplots(
        nrows, ncols, figsize=(width, height), layout="constrained", **kwargs
    )
    return fig, axes


def figure(*, width: float = FULL_WIDTH, height: float) -> Any:
    from gnn_chess.viz.figures import pyplot

    return pyplot().figure(figsize=(width, height), layout="constrained")


def save(fig: Any, out: Path, name: str) -> Path:
    """Write ``out/name.png`` without a software stamp and close the figure."""
    from gnn_chess.viz.figures import pyplot

    path = out / (name if name.endswith(".png") else f"{name}.png")
    fig.savefig(path, metadata=PNG_METADATA)
    pyplot().close(fig)
    return path


def panel(ax: Any, letter: str, title: str = "", *, fontsize: float | None = None) -> Any:
    """Left-aligned panel title: a bold letter, then an optional short title."""
    text = rf"$\mathbf{{{letter}}}$"
    heading = ax.set_title(f"{text}   {title}" if title else text, loc="left")
    if fontsize is not None:
        heading.set_fontsize(fontsize)
    return heading


def contrast_text(rgb: Sequence[float]) -> str:
    """Choose black or white text against a solid sRGB background."""
    channels = [
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in rgb
    ]
    luminance = sum(
        value * weight for value, weight in zip(channels, (0.2126, 0.7152, 0.0722), strict=True)
    )
    return "black" if (luminance + 0.05) / 0.05 >= 1.05 / (luminance + 0.05) else "white"


def label_panels(axes: Sequence[Any], titles: Sequence[str] = ()) -> None:
    for k, ax in enumerate(axes):
        panel(ax, "abcdefghijklmnopqrstuvwxyz"[k], titles[k] if k < len(titles) else "")


def grid(ax: Any, axis: str = "y", which: str = "major") -> None:
    """Light gridlines behind the data on ``axis``."""
    ax.grid(True, axis=axis, which=which, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def point_interval(
    ax: Any,
    x: float,
    y: float,
    low: float,
    high: float,
    colour: str,
    *,
    horizontal: bool = False,
    marker: str = "o",
    size: float = 4.5,
    filled: bool = True,
    linewidth: float = 1.0,
    alpha: float = 1.0,
    label: str | None = None,
    zorder: float = 3,
) -> None:
    """A point estimate (marker) with its interval (a thin line, no caps).

    ``horizontal`` draws the interval along x (``low``..``high`` are x values
    and ``y`` is the row); otherwise along y.
    """
    if horizontal:
        ax.plot([low, high], [y, y], color=colour, lw=linewidth, alpha=alpha, zorder=zorder)
    else:
        ax.plot([x, x], [low, high], color=colour, lw=linewidth, alpha=alpha, zorder=zorder)
    ax.plot(
        x,
        y,
        marker,
        ms=size,
        color=colour,
        mfc=colour if filled else "white",
        mec=colour if not filled else "white",
        mew=1.1 if not filled else 0.5,
        alpha=alpha,
        zorder=zorder + 0.1,
        label=label,
        linestyle="none",
    )


def power_of_ten_formatter() -> Any:
    """Tick labels ``10^k`` for an axis that holds log10 values."""
    from matplotlib.ticker import FuncFormatter

    return FuncFormatter(lambda value, _pos: f"$10^{{{value:g}}}$")


def handle(colour: str, label: str, **kwargs: Any) -> Any:
    """A legend handle: a marker (and line unless ``ls='none'``) in ``colour``."""
    from matplotlib.lines import Line2D

    style: dict[str, Any] = {"marker": "o", "ms": 4.5, "lw": 1.0, "mec": "white", "mew": 0.5}
    style.update(kwargs)
    return Line2D([], [], color=colour, mfc=style.pop("mfc", colour), label=label, **style)


def patch(colour: str, label: str, **kwargs: Any) -> Any:
    from matplotlib.patches import Patch

    return Patch(facecolor=colour, label=label, **kwargs)
