"""Experiment registry (SPEC §31). Every module in this package defines ``EXPERIMENT``.

``scripts/run_experiments.py`` discovers the modules, runs the selected
experiments, merges their JSON into ``output/results.json`` and renders
``docs/results.md``. An experiment returns plain JSON data; its ``render``
turns that data into Markdown lines. Numbers reach documentation only this way.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

Result = dict[str, Any]


@dataclass(frozen=True)
class Experiment:
    key: str  # e.g. "E1"; the sort key in the rendered page
    title: str
    run: Callable[[bool], Result]  # argument: quick
    render: Callable[[Result], list[str]]
    order: float = 0.0


def discover() -> dict[str, Experiment]:
    """Import every experiment module and return the experiments by key."""
    found: dict[str, Experiment] = {}
    for info in pkgutil.iter_modules(__path__):
        module = importlib.import_module(f"{__name__}.{info.name}")
        experiment = getattr(module, "EXPERIMENT", None)
        if isinstance(experiment, Experiment):
            if experiment.key in found:
                raise ValueError(f"duplicate experiment key {experiment.key}")
            found[experiment.key] = experiment
    return dict(sorted(found.items(), key=lambda kv: (kv[1].order, kv[0])))


def table(header: list[str], rows: list[list[object]], align: str | None = None) -> list[str]:
    """Markdown table lines; ``align`` is one character per column (l or r)."""
    spec = align or "l" + "r" * (len(header) - 1)
    rule = ["---:" if a == "r" else "---" for a in spec]
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(rule) + " |"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out
