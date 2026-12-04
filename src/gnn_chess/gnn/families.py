"""Family conformance registry: ``chess:family`` -> cross-boundary check.

A family module registers a check with :func:`register`; the check binds the
parsed document and returns a list of problems (empty when the declaration
agrees with the code). ``scripts/validate_gnn_spec.py`` calls :func:`check`.
Add the defining module to ``FAMILY_MODULES`` so it is imported.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable

from gnn_chess.gnn.spec import GNNSpec

Check = Callable[[GNNSpec], list[str]]
_REGISTRY: dict[str, Check] = {}

FAMILY_MODULES: tuple[str, ...] = (
    "gnn_chess.gnn.binding",
    "gnn_chess.endgames.binding",
    "gnn_chess.kriegspiel.binding",
    "gnn_chess.perception.binding",
    "gnn_chess.gnn.minichess_binding",
    "gnn_chess.gnn.cognition",
)


def register(*families: str) -> Callable[[Check], Check]:
    def decorator(function: Check) -> Check:
        for family in families:
            if family in _REGISTRY:
                raise ValueError(f"family {family!r} registered twice")
            _REGISTRY[family] = function
        return function

    return decorator


def registry() -> dict[str, Check]:
    for module in FAMILY_MODULES:
        importlib.import_module(module)
    return dict(_REGISTRY)


def check(spec: GNNSpec) -> list[str]:
    family = spec.binding("family")
    checks = registry()
    if family not in checks:
        return [f"no conformance check registered for family {family!r}"]
    return checks[family](spec)
