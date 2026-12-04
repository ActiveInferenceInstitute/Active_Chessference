"""Deterministic GNN Markdown emission: number and tensor formatting, sections."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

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
