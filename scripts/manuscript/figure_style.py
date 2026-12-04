"""Shared print palette and matplotlib settings for the manuscript figures."""

from contextlib import AbstractContextManager

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

PAPER = "#ffffff"
INK = "#181715"
GRAPHITE = "#3f3a35"
MUTED = "#5e5a54"
NEUTRAL = "#a8a19a"
LINE = "#c6bfb5"
GRID = "#eae5df"
STRIPE = "#f5f2ee"
FELT = "#215c48"
BURGUNDY = "#842f42"
BRASS = "#8a6026"
SAGE = "#bfd5c8"
BLUSH = "#ebc9cc"
SAND = "#e9d9bb"

# Every rcParam the figure bytes depend on beyond matplotlib's built-in defaults.
# figure_rc() applies these on top of those defaults, never on top of a host
# matplotlibrc. text.hinting is pinned because it changes the rasterized glyphs:
# with matplotlib 3.11.2, "default" (its built-in value) reproduces the committed
# figures and "no_hinting" or "force_autohint" does not.
FIGURE_RC: dict[str, object] = {
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "text.color": INK,
    "text.hinting": "default",
    "axes.labelcolor": INK,
    "axes.facecolor": PAPER,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": LINE,
    "axes.titleweight": "bold",
    "grid.color": LINE,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
}


def figure_rc() -> AbstractContextManager[None]:
    """Draw with matplotlib's built-in defaults plus ``FIGURE_RC``.

    No matplotlibrc on the host (``MATPLOTLIBRC``, the user config directory)
    and no rcParams set by the caller reach the figures inside this context.
    """
    return mpl.style.context(["default", FIGURE_RC])


def contrast_text(rgb: tuple[float, float, float]) -> str:
    """Choose black or white for labels on a continuous color scale."""
    red, green, blue = (
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in rgb
    )
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return PAPER if luminance < 0.179 else "#000000"


def portrait_plate(kicker: str, title: str, description: str) -> tuple[Figure, Axes]:
    """Lay out a white, portrait-oriented front-matter figure."""
    fig = plt.figure(figsize=(8.2, 9.3), facecolor=PAPER)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    ax.hlines(0.959, 0.05, 0.95, color=LINE, lw=0.75)
    ax.hlines(0.959, 0.05, 0.15, color=BRASS, lw=2.3)
    ax.text(0.05, 0.927, kicker, color=BURGUNDY, size=10.5, weight="bold", va="center")
    ax.text(0.05, 0.868, title, color=INK, size=27, family="DejaVu Serif", va="center")
    ax.text(0.05, 0.817, description, color=MUTED, size=11.8, va="center")
    return fig, ax
