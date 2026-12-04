"""Bind the M10 GNN document and register its conformance check."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from gnn_chess.aif.planner import FullBoardParams
from gnn_chess.gnn.binding import bind_full_board, check_full_board
from gnn_chess.gnn.families import register
from gnn_chess.gnn.spec import GNNSpec, GNNSpecError
from gnn_chess.perception.camera import confusion_matrix

MODEL = "perception_m10"
_SHARED_EXCEPT = {"A_sq"}


def perception_noise(spec: GNNSpec) -> float:
    return float(spec.model_parameters["perception_noise"])


def bind_perception(spec: GNNSpec) -> FullBoardParams:
    """Planner parameters of the perceptual model (the M5+M6 binding with its own A_sq)."""
    if spec.binding("family") != "M10":
        raise GNNSpecError(f"{spec.path}: not an M10 document")
    return bind_full_board(replace(spec, bindings={**spec.bindings, "family": "M5+M6"}))


@register("M10")
def conformance_perception(spec: GNNSpec) -> list[str]:
    """A_sq equals the camera model at the declared noise; all else equals M5+M6."""
    from gnn_chess.models import load

    problems = check_full_board(spec)
    if not np.array_equal(spec.tensor("A_sq"), confusion_matrix(perception_noise(spec))):
        problems.append("A_sq differs from gnn_chess.perception.camera.confusion_matrix(noise)")
    base = load(spec.binding("base_model"))
    for name in sorted(set(base.parameters) - _SHARED_EXCEPT):
        if not np.array_equal(spec.tensor(name), base.tensor(name)):
            problems.append(f"{name} differs from the base full-board model")
    if set(spec.variables) != set(base.variables):
        problems.append("state space differs from the base full-board model")
    if spec.connections != base.connections:
        problems.append("connections differ from the base full-board model")
    try:
        bind_perception(spec)
    except (ValueError, KeyError) as exc:
        problems.append(f"binding failed: {exc}")
    return problems
