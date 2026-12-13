"""Figure registry (SPEC §19). Modules named ``gnn_chess.viz.fig_*`` define ``FIGURES``.

``scripts/make_figures.py`` discovers them and writes PNG (and SVG where the
builder emits one) under ``output/figures/`` with a manifest of SHA-256 digests.
A builder receives the merged experiment results and the output directory and
returns the files it wrote. Builders must be deterministic (fixed seeds, no
timestamps in images).
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gnn_chess.viz as viz_package

Builder = Callable[[dict[str, Any], Path], list[Path]]


@dataclass(frozen=True)
class Figure:
    name: str
    caption: str
    build: Builder


def discover() -> dict[str, Figure]:
    found: dict[str, Figure] = {}
    for info in pkgutil.iter_modules(viz_package.__path__):
        if not info.name.startswith("fig_"):
            continue
        module = importlib.import_module(f"gnn_chess.viz.{info.name}")
        for figure in getattr(module, "FIGURES", ()):
            if figure.name in found:
                raise ValueError(f"duplicate figure {figure.name}")
            found[figure.name] = figure
    return dict(sorted(found.items()))


def pyplot() -> Any:
    """Import matplotlib with the non-interactive backend and the house style.

    The style (``gnn_chess.viz.style.RC``) starts from matplotlib's built-in
    defaults, so a system or user ``matplotlibrc`` cannot change a figure, and
    sets DejaVu Sans (bundled with matplotlib) for the paper's 7 in text width.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from gnn_chess.viz.style import RC, register_colour_maps

    register_colour_maps()

    matplotlib.rcdefaults()
    params: Any = plt.rcParams
    params.update(RC)
    return plt
