"""Deterministic GNN Markdown emission: number and tensor formatting, sections."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from gnn_chess.complexity.references import MAX_LEGAL_MOVES

REQUIRED_SECTIONS: tuple[str, ...] = (
    "GNNSection",
    "GNNVersionAndFlags",
    "ModelName",
    "ModelAnnotation",
    "StateSpaceBlock",
    "Connections",
    "InitialParameterization",
    "Equations",
    "Time",
    "ActInfOntologyAnnotation",
    "Footer",
    "Signature",
)


def fmt_float(value: float) -> str:
    """Shortest round-trip decimal (no exponent, always a decimal point).

    Parsing the text back with ``float`` recovers the exact binary value, so a
    document's tensors equal the generator's tensors bit for bit.
    """
    x = float(value)
    if not np.isfinite(x):
        raise ValueError(f"non-finite tensor value {value!r}")
    if x == 0.0:
        return "0.0"
    return str(np.format_float_positional(x, unique=True, trim="0"))


def _tuple(array: np.ndarray) -> str:
    if array.ndim == 1:
        return "(" + ",".join(fmt_float(v) for v in array) + ")"
    return "(" + ",".join(_tuple(sub) for sub in array) + ")"


def fmt_tensor(values: ArrayLike) -> str:
    """Format an array in GNN brace/parenthesis notation, one top-level entry per line."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        return "{(" + fmt_float(float(array)) + ")}"
    if array.ndim == 1:
        return "{" + _tuple(array) + "}"
    rows = ",\n  ".join(_tuple(sub) for sub in array)
    return "{\n  " + rows + "\n}"


def parameter(name: str, values: ArrayLike) -> str:
    return f"{name}={fmt_tensor(values)}"


def declaration(name: str, size: int, data_type: str, comment: str) -> str:
    """A StateSpaceBlock line declaring a symbolic dimension's concrete size.

    GNN v6's type checker resolves a dimension token only when the block
    declares a variable of that name, so each dynamic dimension is declared
    once with the bound the repository's accounting documents. The tensors
    still name the dimension; the binding records that its runtime size varies.
    """
    return f"{name}[{size},type={data_type}]   # {comment}"


def legal_moves_declaration() -> str:
    """Declare the dynamic legal-move count with its standard-chess bound."""
    return declaration(
        "num_legal_moves",
        MAX_LEGAL_MOVES,
        "int",
        "dynamic legal-move list: 218 is the largest known count",
    )


def board_states_declaration(size: int) -> str:
    """Declare the joint size of the board factors."""
    return declaration("num_board_states", size, "int", "joint size of the board factors")


def policy_declaration(size: int) -> str:
    """Declare the policy index of ``G`` with one entry per candidate action."""
    return declaration("pi", size, "float", "policy vector: one entry per candidate action")


def document(title: str, sections: Sequence[tuple[str, str]]) -> str:
    """Assemble a GNN Markdown document; the 12 required sections must be present."""
    names = [name for name, _ in sections]
    missing = [name for name in REQUIRED_SECTIONS if name not in names]
    if missing:
        raise ValueError(f"document is missing required sections: {missing}")
    if len(set(names)) != len(names):
        raise ValueError("duplicate section names")
    parts = [f"# {title}\n"]
    for name, body in sections:
        parts.append(f"## {name}\n{body.strip()}\n")
    return "\n".join(parts)
