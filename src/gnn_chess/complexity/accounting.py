"""Exact size accounting from parsed GNN documents, and the upstream estimator's heuristics.

All joint sizes are kept as log10 values so that 13^64-scale numbers never
overflow. Symbolic dimensions are resolved by documented bounds:

* ``num_legal_moves``: 218, the largest legal-move count known for standard
  chess (checked on :data:`references.MAX_MOVES_FEN` by both oracles); it is a
  loose bound for the 5x5 minichess model, which the accounting flags;
* ``num_board_states``: the joint size of a model's own board factors;
* ``pi`` (the policy index of ``G``): resolved like ``num_legal_moves``.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from gnn_chess.complexity.references import MAX_LEGAL_MOVES
from gnn_chess.gnn.spec import GNNSpec, verified_parser

BYTES_PER_FLOAT = 8  # this repository's arrays are float64
TENSOR_PREFIXES = ("A", "B", "C", "D", "E", "W", "beta", "eval", "k_", "draw", "gamma")


def _is_hidden(name: str) -> bool:
    return name == "s" or name.startswith("s_f")


def _log10_dim(size: int, reference: str | None, board_log10: float) -> tuple[float, str | None]:
    if reference is None:
        return math.log10(size), None
    if reference in ("num_legal_moves", "pi", "π"):
        return math.log10(MAX_LEGAL_MOVES), reference
    if reference == "num_board_states":
        return board_log10, reference
    return math.log10(max(size, 1)), reference


def board_factor_log10(spec: GNNSpec) -> float:
    """Joint log10 size of the factors the oracle transition reads (board + auxiliaries)."""
    targets = {t for s, kind, t in spec.connections if s.startswith("B_board") and kind}
    sources = {s for s, _, t in spec.connections if t == "B_board"}
    names = (targets | sources) & {n for n in spec.variables if _is_hidden(n)}
    return float(sum(math.log10(spec.variables[n].dimensions[0]) for n in names))


def account(spec: GNNSpec, model_file: Path) -> dict[str, Any]:
    """Exact accounting for one parsed model."""
    board_log10 = board_factor_log10(spec)
    hidden_log10 = 0.0
    symbolic: set[str] = set()
    for name, variable in spec.variables.items():
        if not _is_hidden(name):
            continue
        value, ref = _log10_dim(variable.dimensions[0], variable.references[0], board_log10)
        hidden_log10 += value
        if ref:
            symbolic.add(ref)
    inline_values = 0
    for name in spec.parameters:
        try:
            inline_values += int(np.asarray(spec.parameters[name], dtype=float).size)
        except (TypeError, ValueError):
            continue
    tensors: dict[str, float] = {}
    for name, variable in spec.variables.items():
        if not name.startswith(TENSOR_PREFIXES):
            continue
        total = 0.0
        for size, ref in zip(variable.dimensions, variable.references, strict=False):
            value, used = _log10_dim(size, ref, board_log10)
            total += value
            if used:
                symbolic.add(used)
        tensors[name] = round(total, 4)
    tier = spec.binding("tier") if "tier" in spec.bindings else "?"
    oracle_tier = "T-C" in tier
    # The dense joint transition an oracle replaces: |S|^2 x |U| over the board factors.
    controls = [v for n, v in spec.variables.items() if n.startswith("u_c") or n == "u"]
    control_log10 = 0.0
    for control in controls:
        value, used = _log10_dim(control.dimensions[0], control.references[0], board_log10)
        control_log10 += value
        if used:
            symbolic.add(used)
    dense_b_log10 = 2 * board_log10 + control_log10 if oracle_tier and board_log10 else None
    sidecars = [
        model_file.parent / spec.bindings[key]
        for key in spec.bindings
        if key == "sidecar" and (model_file.parent / spec.bindings[key]).is_file()
    ]
    return {
        "family": spec.bindings.get("family", "?"),
        "tier": tier,
        "variables": len(spec.variables),
        "hidden_factors": sum(1 for n in spec.variables if _is_hidden(n)),
        "hidden_state_log10": round(hidden_log10, 4),
        "board_factor_log10": round(board_log10, 4),
        "dense_transition_log10_entries": round(dense_b_log10, 4) if dense_b_log10 else None,
        "inline_values": inline_values,
        "inline_bytes": inline_values * BYTES_PER_FLOAT,
        "largest_tensor": max(tensors, key=lambda k: tensors[k]) if tensors else None,
        "largest_tensor_log10_entries": max(tensors.values()) if tensors else None,
        "declared_dense_log10_entries": round(
            math.log10(sum(10**v for v in tensors.values() if v < 300)) if tensors else 0.0, 4
        ),
        "sidecar_bytes": sum(p.stat().st_size for p in sidecars),
        "file_bytes": model_file.stat().st_size,
        "symbolic_dimensions": sorted(symbolic),
    }


def gnn_estimates(model_file: Path) -> dict[str, Any]:
    """The pinned GNN resource estimator's heuristics for one document.

    ``gnn.type_checker.estimation`` is outside GNN's declared consumer surfaces;
    it runs only after the parser pin is verified, and failures are recorded,
    not raised. Memory and storage are in KB as the estimator reports them.
    """
    verified_parser()
    try:
        from gnn.type_checker.estimation import GNNResourceEstimator
    except ImportError as exc:  # pragma: no cover - pinned wheel ships it
        return {"ok": False, "error": f"estimator unavailable: {exc}"}
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        raw = GNNResourceEstimator().estimate_from_file(str(model_file))
    except Exception as exc:  # upstream heuristics are not our contract
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        logging.disable(previous)
    if raw.get("error"):
        return {"ok": False, "error": str(raw["error"])}
    flops = raw.get("flops_estimate") or {}
    timing = raw.get("inference_time_estimate") or {}
    complexity = raw.get("complexity") or {}
    return {
        "ok": True,
        "memory_kb": raw.get("memory_estimate"),
        "storage_kb": raw.get("storage_estimate"),
        "inference_estimate": raw.get("inference_estimate"),
        "total_flops": flops.get("total_flops"),
        "cpu_time_us": timing.get("cpu_time_us"),
        "state_space_complexity": complexity.get("state_space_complexity"),
        "total_state_space_dim": complexity.get("total_state_space_dim"),
        "overall_complexity": complexity.get("overall_complexity"),
        "graph_density": complexity.get("graph_density"),
    }
