"""Heatmaps of every tensor the packaged GNN documents declare (SPEC §19).

One figure per packaged model, ``matrices_<model>``: small multiples with one
panel per declared tensor, titled with its GNN name and declared shape. Every
value is read from the parsed document (``gnn_chess.models.load``); the T-B
endgame tables are read from their digest-pinned sidecars through
``gnn_chess.endgames.tablebase``. Nothing is re-derived or invented here.

* A *declared tensor* is a StateSpaceBlock variable that is not a random or
  runtime variable (hidden state, observation, action, policy, expected free
  energy, time); see :func:`declared_tensors`.
* Probability tensors (likelihoods, transitions, priors, habits and the
  probability scalars) use a sequential map fixed to [0, 1]; preferences,
  weights and any other signed tensor use a diverging map centred at zero;
  other non-negative tensors (precisions, concentrations, bounds) use a second
  sequential map from zero to their maximum. Scalars are printed.
* 3-D tensors ``B[s', s, u]`` (read in the document's ``b_tensor_order``) show
  every slice of the last axis when there are at most ``MAX_SLICES``, otherwise
  the first ``MAX_SLICES`` slices and the sum over that axis.
* Tensors without inline values (oracle-defined, dynamic dimensions, or derived
  from a sidecar) are listed in a note panel. For the endgame transitions the
  sidecar itself is summarised and the panels say so.
* The Kriegspiel (M9) tensors that are recomputed from the observed White king
  and rook squares are drawn *at position*: evaluated by the model code
  (:mod:`gnn_chess.kriegspiel.tensors`) at one stated placement, the start of
  E8's first game (:data:`POSITION`), and titled with it.

:func:`inventory` lists every tensor of every model with how it was drawn; the
supplement captions are generated from it. :func:`tensor_views` and
:func:`endgame_summaries` return the arrays and named axes behind the panels
(the model explorer, ``scripts/explorer/build_models.py``, draws the same ones).
"""

from __future__ import annotations

import itertools
import re
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gnn_chess.gnn.spec import GNNSpec
from gnn_chess.viz import style
from gnn_chess.viz.figures import Builder, Figure, pyplot

FloatArray = NDArray[np.float64]

WIDTH = style.FULL_WIDTH  # inches: the text width
MAX_HEIGHT = 9.3  # inches: one page of the manuscript (9.9 in text height) with its caption
MAX_SLICES = 4
MAX_ANNOTATED = 12  # vectors up to this length print their values

KINDS = ("probability", "preference", "weight", "other")
DRAWN = ("full", "slices", "summary", "at position", "not drawn")

RUNTIME_ONTOLOGY = frozenset(
    {
        "HiddenState",
        "NextHiddenState",
        "Observation",
        "Action",
        "PolicyVector",
        "ExpectedFreeEnergy",
        "Time",
    }
)
_RUNTIME_NAME = re.compile(r"^(?:[sou](?:_[a-z]+\d*|_prime)?|π|pi|G|t)$")
_PROBABILITY_ONTOLOGY = frozenset(
    {"LikelihoodMatrix", "TransitionMatrix", "Prior", "PriorOverHiddenStates", "Habit"}
)
_PROBABILITY_SCALARS = frozenset({"p_capture", "plan_commitment"})
_B_ORDERS = {
    "next_state_previous_state_action": (0, 1, 2),
    "action_next_state_previous_state": (1, 2, 0),
}
_BRACES = re.compile(r"\{([^{}]*)\}")
_FACTOR = re.compile(r"^[so]_[fm](\d+)$")
#: Comment keyword -> ChessBinding list that names the values (used when lengths agree).
_KEYWORD_BINDINGS = (
    ("opponent type", "opponent_types"),
    ("outcome", "outcomes"),
    ("en passant", "en_passant_values"),
    ("strategic situation", "situations"),
    ("plan", "plans"),
    ("phase", "phase_values"),
    ("material balance", "material_values"),
    ("danger", "danger_values"),
    ("referee response", "responses"),
    ("announcement", "announcements"),
    ("position", "states"),
)
#: Abstract-model variables named by ChessBinding lists (SPEC Appendix A).
_NAME_BINDINGS = {"s": "states", "s_prime": "states", "o": "observations", "u": "actions"}
#: Parameter tensors whose axes are named by ChessBinding lists: (rows, columns).
_PARAMETER_AXES: dict[str, tuple[str | None, str]] = {
    "W_opp": ("opponent_types", "features"),
    "W_plan": ("plans", "features"),
    "W_eval": (None, "features"),
    "beta_opp": (None, "opponent_types"),
    "beta_prior": (None, "opponent_types"),
}

_SEQUENTIAL = style.PROBABILITY_CMAP  # probabilities, fixed to [0, 1]
_DIVERGING = "RdBu"  # signed values, centred at zero: red negative, blue positive
_MAGNITUDE = "YlOrBr"  # other non-negative values (precisions, bounds, moves to mate)
_MISSING = style.GRID  # cells with no value (e.g. impossible piece placements)
#: The matplotlib colour map of each colour scale, and the colour of a cell without a value.
COLOUR_MAPS = {"probability": _SEQUENTIAL, "diverging": _DIVERGING, "magnitude": _MAGNITUDE}
MISSING_COLOUR = _MISSING
_CELL_LINE = style.LIGHT_GREY
# Retain the dense supplement's measured panel geometry and stable page labels.
_TICK = 7.0
_LABEL = 7.5
_TITLE = 8.0
_LETTERS = "abcdefghijklmnopqrstuvwxyz"


# --------------------------------------------------------------------------- tensors


def declared_tensors(spec: GNNSpec) -> tuple[str, ...]:
    """StateSpaceBlock variables that are model tensors, in declaration order."""
    dimensions = spec.dimension_names()
    return tuple(
        name
        for name in spec.variables
        if name not in dimensions
        and spec.ontology.get(name) not in RUNTIME_ONTOLOGY
        and not _RUNTIME_NAME.match(name)
    )


def tensor_kind(spec: GNNSpec, name: str) -> str:
    """``probability``, ``preference``, ``weight`` or ``other`` (from the ontology and name)."""
    ontology = spec.ontology.get(name)
    if ontology in _PROBABILITY_ONTOLOGY or name in _PROBABILITY_SCALARS:
        return "probability"
    if re.match(r"^(?:A|B|D)(?:_|$)", name) or name == "E":
        return "probability"
    if ontology == "LogPreferenceVector" or re.match(r"^C(?:_|$)", name):
        return "preference"
    if name.startswith("W_"):
        return "weight"
    return "other"


def _shape(spec: GNNSpec, name: str) -> str:
    variable = spec.variables[name]
    return "×".join(
        ref if ref is not None else str(dim)
        for dim, ref in zip(variable.dimensions, variable.references, strict=True)
    )


def _comment(spec: GNNSpec, name: str) -> str:
    return (spec.variables[name].comment or "").strip()


def _b_order(spec: GNNSpec) -> tuple[int, int, int]:
    order = str(spec.model_parameters.get("b_tensor_order", "next_state_previous_state_action"))
    return _B_ORDERS[order]


def canonical(spec: GNNSpec, name: str) -> FloatArray:
    """An inline tensor; 3-D tensors are returned as ``[next, previous, slice]``."""
    value = spec.tensor(name)
    if value.ndim == 3:
        next_axis, previous_axis, slice_axis = _b_order(spec)
        value = np.transpose(value, (next_axis, previous_axis, slice_axis))
    return value


def _endgame_material(spec: GNNSpec) -> str | None:
    if "sidecar" not in spec.bindings:
        return None
    from gnn_chess.endgames.binding import MATERIAL_BY_NAME

    return MATERIAL_BY_NAME[spec.binding("material")]


# ------------------------------------------------------------------ stated position


@dataclass(frozen=True)
class Position:
    """The position at which tensors recomputed from observed squares are drawn."""

    fen: str
    white_king: int
    rook: int
    source: str
    attempts: tuple[str, ...]  # u_c0 at this position: attempts on White's own view, sorted UCI

    @property
    def label(self) -> str:
        """White's pieces, the only squares the tensors depend on (e.g. ``Kb8 Rg1``)."""
        from gnn_chess.oracle.board import square_name

        return f"K{square_name(self.white_king)} R{square_name(self.rook)}"


@cache
def stated_position() -> Position:
    """The start of E8's first game (seed ``SEED_BASE``): M9's position tensors are drawn there."""
    import random

    from gnn_chess.experiments.e08_kriegspiel import SEED_BASE
    from gnn_chess.kriegspiel.game import random_start
    from gnn_chess.kriegspiel.rules import attempts, to_position
    from gnn_chess.oracle.board import to_fen

    wk, wr, bk = random_start(random.Random(SEED_BASE))
    return Position(
        to_fen(to_position(wk, wr, bk)),
        wk,
        wr,
        f"the start of E8's first game, seed {SEED_BASE}",
        tuple(attempt.uci() for attempt in attempts(wk, wr)),
    )


#: Per family: the tensors declared without inline values that are drawn at the stated position.
POSITION_TENSORS = {"M9": ("A_m0", "A_m1", "A_m4", "A_m5", "B_f0", "B_white", "D_f0")}
_BLANK = "columns for squares where the Black king cannot stand are blank"
_BLANK_BLACK = (
    "columns for squares where the Black king cannot stand or has no legal move are blank"
)
_POSITION_NOTES = {
    "A_m0": f"referee response to each attempt (one slice per attempt); {_BLANK}",
    "A_m1": f"announcement after Black's move under the defender model; {_BLANK_BLACK}",
    "A_m4": f"area of the rook-bounded box that holds the king; {_BLANK}",
    "A_m5": f"Chebyshev distance between the kings; {_BLANK}",
    "B_f0": f"defender model, Black to move; {_BLANK_BLACK}",
    "B_white": "White's king (s_f1) and rook (s_f2) squares after each attempt, one panel each",
    "D_f0": "uniform over the squares where the Black king can stand",
}


def _at_position(spec: GNNSpec, name: str) -> bool:
    family = spec.bindings.get("family", "")
    return name not in spec.parameters and name in POSITION_TENSORS.get(family, ())


def treatment(spec: GNNSpec, name: str) -> tuple[str, str]:
    """How a tensor is drawn and why: ``(drawn, note)``."""
    comment = _comment(spec, name)
    if name not in spec.parameters:
        if _endgame_material(spec) is not None and name == "B_f0":
            return "summary", (
                "sidecar summary: share of the non-terminal states in which each slot is a "
                "legal move (other slots lead to FORFEIT), and the tablebase the defender "
                "policy reads (moves to mate, share won)"
            )
        if _at_position(spec, name):
            position = stated_position()
            value = tensor_views(spec, name)[0].value
            slices = ""
            if value.ndim == 3 and value.shape[2] > MAX_SLICES:
                slices = (
                    f"; first {MAX_SLICES} of {value.shape[2]} slices and the sum over the "
                    "last axis"
                )
            return "at position", (
                f"at position {position.label} (FEN {position.fen}, {position.source}), "
                f"computed by gnn_chess.kriegspiel.tensors: {_POSITION_NOTES[name]}{slices}"
            )
        reason = comment or "no inline value"
        return "not drawn", f"no inline value in the document: {reason}"
    value = canonical(spec, name)
    if value.size == 1:
        return "full", "scalar, value printed"
    if value.ndim == 3 and value.shape[2] > 1:
        if value.shape[2] <= MAX_SLICES:
            return "slices", f"every one of the {value.shape[2]} slices"
        return "slices", (
            f"first {MAX_SLICES} of {value.shape[2]} slices and the sum over the last axis"
        )
    return "full", ""


def _entries(model: str, spec: GNNSpec) -> list[dict[str, str]]:
    layout = _layout(model)
    files = layout.files()
    marks: dict[str, list[tuple[int, str]]] = {}
    for part, panel, letter in layout.lettered():
        marks.setdefault(panel.tensor, []).append((part, letter))
    scalar_part = next(
        (
            k
            for k, rows in enumerate(layout.parts)
            for row in rows
            for item in row.items
            if isinstance(item, _Scalars) or (isinstance(item, _Note) and item.scalars)
        ),
        len(files) - 1,
    )
    entries = []
    for name in declared_tensors(spec):
        drawn, note = treatment(spec, name)
        found = marks.get(name, [])
        if found:
            file = files[found[0][0]]
        elif drawn == "full":  # a scalar, printed in the scalars box
            file = files[scalar_part]
        else:  # listed in the note on the last page
            file = files[-1]
        entries.append(
            {
                "model": model,
                "figure": f"matrices_{model}",
                "file": file,
                "panels": _span([letter for _, letter in found]),
                "tensor": name,
                "shape": _shape(spec, name),
                "kind": tensor_kind(spec, name),
                "drawn": drawn,
                "note": note,
            }
        )
    return entries


def _span(letters: Sequence[str]) -> str:
    """``c``, ``c–f`` for a run of consecutive panel letters, else a comma list."""
    if len(letters) <= 1:
        return "".join(letters)
    order = _letters(26 * 27)
    first = order.index(letters[0])
    if order[first : first + len(letters)] == list(letters):
        return f"{letters[0]}–{letters[-1]}"
    return ", ".join(letters)


def inventory() -> list[dict[str, str]]:
    """Every declared tensor of every packaged model and how its figure draws it.

    Keys: ``model``, ``figure`` (registry name), ``file`` (the PNG holding the
    tensor), ``panels`` (its panel letters, ``c`` or ``c–f``; empty for printed
    scalars and tensors not drawn), ``tensor``, ``shape`` (declared,
    ``×``-joined, symbolic dimensions kept), ``kind`` (one of :data:`KINDS`),
    ``drawn`` (one of :data:`DRAWN`) and ``note``.
    """
    from gnn_chess.models import load, model_names

    rows: list[dict[str, str]] = []
    for model in model_names():
        rows.extend(_entries(model, load(model)))
    return rows


# ------------------------------------------------------------------------------ axes


@dataclass(frozen=True)
class Axis:
    title: str
    labels: tuple[str, ...]


def _index_axis(title: str, n: int, start: int = 0) -> Axis:
    return Axis(title, tuple(str(i + start) for i in range(n)))


def _binding_list(spec: GNNSpec, key: str, n: int) -> tuple[str, ...] | None:
    if key not in spec.bindings:
        return None
    items = spec.binding_list(key)
    return items if len(items) == n else None


def _castling(spec: GNNSpec, n: int) -> tuple[str, ...] | None:
    match = re.fullmatch(r"bitmask\((.*)\)", spec.bindings.get("castling_encoding", ""))
    if match is None:
        return None
    bits = [(letter, int(value)) for letter, value in re.findall(r"(\w)=(\d+)", match.group(1))]
    if 1 << len(bits) != n:
        return None
    return tuple("".join(c for c, b in bits if v & b) or "–" for v in range(n))


def _square_names(n: int) -> tuple[str, ...]:
    from gnn_chess.oracle.board import square_name

    return tuple(square_name(i) for i in range(n))


def _fmt(value: float) -> str:
    if value == round(value) and abs(value) < 1e6:
        return str(round(value))
    return f"{value:.2g}" if abs(value) < 1 else f"{value:.3g}"


def _describe(spec: GNNSpec, var: str) -> str:
    text = _BRACES.sub("", _comment(spec, var))
    text = re.sub(r"\(.*?\)", "", text).split(",")[0].strip(" ,:;")
    if not text and var in _NAME_BINDINGS:
        text = _NAME_BINDINGS[var]
    return _short(text, 48)


def _short(text: str, limit: int) -> str:
    """Cut ``text`` at a word boundary so it fits ``limit`` characters."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[: limit - 1].rsplit(" ", 1)[0]
    return cut.rstrip(" ,:;.") + "…"


def _connected(spec: GNNSpec, name: str) -> list[str]:
    found: list[str] = []
    for source, _, target in spec.connections:
        other = target if source == name else source if target == name else None
        if other is not None and other not in found:
            found.append(other)
    return found


def _generator(spec: GNNSpec, var: str) -> str | None:
    """The single state factor observed through the likelihood that emits ``var``."""
    for name in _connected(spec, var):
        if not name.startswith("A"):
            continue
        states = [s for s in _connected(spec, name) if s.startswith("s")]
        if len(states) == 1:
            return states[0]
    return None


def var_labels(spec: GNNSpec, var: str, n: int, depth: int = 0) -> tuple[str, ...] | None:
    comment = _comment(spec, var).lower()
    factor = _FACTOR.match(var)
    if (
        factor is not None
        and spec.bindings.get("encoding") == "square_factor"
        and "squares" in spec.bindings
        and int(factor.group(1)) < len(spec.binding_list("squares"))
    ):
        return _binding_list(spec, "square_values", n)
    for match in _BRACES.finditer(_comment(spec, var)):
        items = tuple(item.strip() for item in match.group(1).split(","))
        if len(items) == n:
            return items
    if var in _NAME_BINDINGS and (named := _binding_list(spec, _NAME_BINDINGS[var], n)):
        return named
    if "castling" in comment:
        return _castling(spec, n)
    for keyword, key in _KEYWORD_BINDINGS:
        if keyword in comment and (named := _binding_list(spec, key, n)):
            return named
    if "square" in comment and (n == 64 or (n == 65 and "captured" in comment)):
        return _square_names(64) + (("captured",) if n == 65 else ())
    if "gap bin" in comment and "gap_thresholds" in spec.parameters:
        edges = [_fmt(float(v)) for v in spec.tensor("gap_thresholds")]
        if len(edges) == n - 1:
            middle = tuple(f"{a}–{b}" for a, b in itertools.pairwise(edges))
            return (f"<{edges[0]}", *middle, f"≥{edges[-1]}")
    if "readout bin" in comment and "eval_bins" in spec.parameters:
        bins = spec.tensor("eval_bins")
        if bins.size == n:
            return tuple(_fmt(float(v)) for v in bins)
    if var.startswith("o") and depth == 0 and (state := _generator(spec, var)) is not None:
        return var_labels(spec, state, n, depth + 1)
    return None


def var_axis(spec: GNNSpec, var: str | None, n: int, fallback: str = "index") -> Axis:
    if var is None:
        return _index_axis(fallback, n)
    labels = var_labels(spec, var, n)
    description = _describe(spec, var)
    if not description and var.startswith("o") and (state := _generator(spec, var)) is not None:
        observed = _describe(spec, state)
        description = _short(f"observed {observed}", 48) if observed else ""
    if "readout bin" in _comment(spec, var).lower() and labels is not None:
        description = "readout bin centre (pawns)"
    title = f"{var}: {description}" if description else var
    if labels is None:
        return _index_axis(title, n)
    return Axis(title, labels)


def _observation_of(spec: GNNSpec, name: str) -> str | None:
    if name.startswith("C_m"):
        candidate = "o_m" + name[3:]
        return candidate if candidate in spec.variables else None
    observations = [v for v in spec.variables if spec.ontology.get(v) == "Observation"]
    linked = [v for v in _connected(spec, name) if v in observations]
    if linked:
        return linked[0]
    return observations[0] if len(observations) == 1 else None


def _state_of(spec: GNNSpec, name: str, n: int) -> str | None:
    targets = [t for s, kind, t in spec.connections if s == name and kind == ">" and t[0] == "s"]
    candidates = targets + [v for v in _connected(spec, name) if v.startswith("s")]
    for var in candidates:
        if spec.variables[var].dimensions[0] == n:
            return var
    return None


def _action_of(spec: GNNSpec, name: str, n: int, exclude: Sequence[str] = ()) -> str | None:
    linked = [v for v in _connected(spec, name) if v not in exclude and v[0] in "su"]
    for var in linked:
        if spec.variables[var].dimensions[0] == n:
            return var
    actions = [v for v in spec.variables if spec.ontology.get(v) == "Action"]
    for var in linked + actions:
        if var.startswith("u"):
            return var
    return None


def tensor_axes(spec: GNNSpec, name: str, shape: tuple[int, ...]) -> list[Axis]:
    """One axis per dimension of the (canonical) tensor."""
    if name == "A_sq":
        values = _binding_list(spec, "square_values", shape[0])
        if values is not None:
            return [Axis("o: observed square value", values), Axis("s: square value", values)]
    if name in _PARAMETER_AXES:
        rows_key, cols_key = _PARAMETER_AXES[name]
        keys = [rows_key, cols_key] if len(shape) == 2 else [cols_key]
        axes = []
        for key, n in zip(keys, shape, strict=True):
            labels = _binding_list(spec, key, n) if key else None
            title = (key or "index").replace("_", " ")
            axes.append(Axis(title, labels) if labels else _index_axis(title, n))
        return axes
    if re.match(r"^A(?:_|$)", name) and len(shape) in (2, 3):
        observation = next(
            (v for v in _connected(spec, name) if v.startswith("o")),
            None,
        )
        state = _state_of(spec, name, shape[1])
        axes = [var_axis(spec, observation, shape[0]), var_axis(spec, state, shape[1])]
        if len(shape) == 3:  # a likelihood that also depends on the action: A[o, s, u]
            action = _action_of(spec, name, shape[2], exclude=[state] if state else [])
            axes.append(var_axis(spec, action, shape[2], "slice"))
        return axes
    if re.match(r"^B(?:_|$)", name) and len(shape) in (2, 3):
        state = _state_of(spec, name, shape[0])
        next_axis = var_axis(spec, state, shape[0])
        previous = var_axis(spec, state, shape[1])
        variable = state or "state"
        axes = [
            Axis(f"next {variable}", next_axis.labels),
            Axis(f"previous {variable}", previous.labels),
        ]
        if len(shape) == 3:
            action = _action_of(spec, name, shape[2], exclude=[state] if state else [])
            axes.append(var_axis(spec, action, shape[2], "slice"))
        return axes
    if len(shape) == 1:
        if re.match(r"^C(?:_|$)", name):
            return [var_axis(spec, _observation_of(spec, name), shape[0])]
        if re.match(r"^D(?:_|$)", name):
            return [var_axis(spec, _state_of(spec, name, shape[0]), shape[0])]
        if name == "E":
            return [var_axis(spec, _action_of(spec, name, shape[0]), shape[0])]
        for target in _connected(spec, name):
            observation = _observation_of(spec, target) if target.startswith("A") else None
            if observation and spec.variables[observation].dimensions[0] == shape[0]:
                return [_index_axis(f"{observation} bin (index)", shape[0])]
    return [_index_axis("index", n) for n in shape]


# ----------------------------------------------------------------------------- views


@dataclass(frozen=True)
class View:
    """The values behind a tensor's panels, with one named axis per dimension.

    ``value`` is 1-D, 2-D or 3-D (read as ``[next, previous, slice]``); ``NaN``
    marks a cell without a value. ``scale`` is ``probability`` (fixed 0–1),
    ``diverging`` (centred at zero) or ``magnitude`` (zero to the maximum).
    ``detail`` replaces the comment line under the name and shape in a panel
    title; ``heading`` replaces the whole title (sidecar summaries). A
    ``board`` view is an 8 × 8 board with rank 8 on top.
    """

    tensor: str
    value: FloatArray
    axes: tuple[Axis, ...]
    scale: str
    detail: str = ""
    heading: str = ""
    style: str = "matrix"


def tensor_views(spec: GNNSpec, name: str) -> list[View]:
    """What the panels of a declared tensor draw: its inline value, or its values at the
    stated position (one view, or two for M9's ``B_white``); empty when it is not drawn."""
    if name in spec.parameters:
        value = canonical(spec, name)
        axes = tuple(tensor_axes(spec, name, value.shape))
        return [View(name, value, axes, colour_scale(tensor_kind(spec, name), value))]
    if _at_position(spec, name):
        return _position_views(spec)[name]
    return []


def _position_views(spec: GNNSpec) -> dict[str, list[View]]:
    """M9's position-dependent tensors at :func:`stated_position`, from the model code."""
    from gnn_chess.kriegspiel.tensors import tensors_at

    position = stated_position()
    arrays = tensors_at(position.white_king, position.rook, float(spec.tensor("p_capture")[0]))
    at = f"at position {position.label}"
    attempt = var_axis(spec, "u_c0", len(position.attempts))
    attempts = Axis(attempt.title, position.attempts)
    views: dict[str, list[View]] = {}
    for name in POSITION_TENSORS["M9"]:
        if name == "B_white":
            continue
        value = arrays[name]
        axes = tensor_axes(spec, name, value.shape)
        if value.ndim == 3:
            axes[2] = attempts
        detail = at
        if name == "D_f0":  # a pale uniform strip: say what it holds
            support = int(np.count_nonzero(value))
            detail = f"{at}: 1/{support} on each of {support} squares"
        views[name] = [View(name, value, tuple(axes), "probability", detail=detail)]
    pieces = (("B_white_king", "s_f1", "White king"), ("B_white_rook", "s_f2", "rook"))
    views["B_white"] = []
    for key, variable, piece in pieces:
        value = arrays[key]
        square = var_axis(spec, variable, value.shape[0])
        rows = Axis(f"next {square.title}", square.labels)
        views["B_white"].append(
            View("B_white", value, (rows, attempts), "probability", detail=f"{at}: next {piece}")
        )
    return views


# ---------------------------------------------------------------------------- panels

_PAD = 3.5 / 72  # inches between an axis and its tick labels (tick length and pad)
_BAR = 0.36  # inches taken by a colour bar and its tick labels
_GAP = 0.08  # inches of padding around a panel
_ZOOMS = (1.0, 0.92, 0.85)  # cell scales tried until a figure fits one page, then parts
_WIDE_ROWS = 8  # a matrix with at most this many rows and over 24 columns is laid out wide
_COLUMN = 0.13  # inches per column of a tall matrix: room for a rotated tick label
_TALL = 2.75  # inches: image height of a tall matrix (over 24 rows, at most 24 columns)


@dataclass(frozen=True)
class _Panel:
    title: str
    data: FloatArray  # 2-D; vectors are 1 × n
    scale: str  # probability | diverging | magnitude
    rows: Axis
    cols: Axis
    style: str = "matrix"  # matrix | strip | board
    annotate: bool = False
    image: float = 0.0  # image width in inches; 0 derives it from the cell size
    height: float = 0.0  # image height in inches (tall matrices); 0 derives it from the cells
    zoom: float = 1.0  # scale of derived cell sizes
    tensor: str = ""  # the declared tensor this panel draws or summarises
    share_y: bool = False  # a later slice: the first slice of its row labels the rows

    @property
    def dims(self) -> tuple[int, int]:
        rows, cols = self.data.shape
        return int(rows), int(cols)

    @property
    def big(self) -> bool:
        return max(self.dims) > 24

    @property
    def wide(self) -> bool:
        """Few rows and many columns: laid out with the long strips."""
        rows, cols = self.dims
        return self.style == "matrix" and rows <= _WIDE_ROWS and cols > 24

    @property
    def long(self) -> bool:
        return self.style == "strip" and self.dims[1] > MAX_ANNOTATED

    @property
    def text_size(self) -> float:
        """Size reserved for printed values in the dense panel layout."""
        return _TICK if max(self.dims) <= 8 else _TICK - 1.0

    def cell(self) -> float:
        _rows, cols = self.dims
        if self.image:
            return self.zoom * self.image / cols
        if self.annotate:  # printed values keep their size
            values = [_fmt(float(v)) for v in self.data.reshape(-1)]
            return max(self.zoom * self._cell(), _text_width(values, self.text_size) + 0.035)
        if self.style == "matrix" and not (self.big or self.wide):
            return max(self.zoom * self._cell(), 0.105)  # tick labels stay legible
        return self.zoom * self._cell()

    def _cell(self) -> float:
        rows, cols = self.dims
        values = [_fmt(float(v)) for v in self.data.reshape(-1)] if self.annotate else []
        text = _text_width(values, self.text_size) + 0.06
        if self.style == "strip":
            if self.long:
                return 3.0 / cols
            labels = _text_width(_ticks(self.cols, cols)[1], _TICK) + 0.05
            return max(0.27, text, labels if labels <= 0.36 else 0.0)
        if self.style == "board":
            return 0.2
        if self.wide:
            return 3.0 / cols
        if self.big:
            return 2.75 / max(rows, cols)
        cell = min(max(1.5 / max(rows, cols), 0.115), 0.26)
        return max(cell, text) if self.annotate else cell

    def geometry(self) -> _Geometry:
        """Image size and the room its labels, title and colour bar need, in inches."""
        rows, cols = self.dims
        cell = self.cell()
        width = cols * cell
        height = self.image_height()
        x_labels = _ticks(self.cols, cols, width)[1]
        rotated = _rotated(x_labels, width / len(x_labels))
        x_ticks = _text_width(x_labels, _TICK) if rotated else _line(_TICK)
        x_title = self.x_title()
        below = _PAD + x_ticks + 0.03 + _line(_LABEL, x_title)
        above = _line(_TITLE, self.title) + 0.05
        left = 0.1 if self.long else 0.0  # the first tick label is centred on the left edge
        if self.share_y:
            left = _PAD
        elif self.style != "strip":
            y_labels = _ticks(self.rows, rows, height)[1]
            y_title = self.y_title()
            left = _PAD + _text_width(y_labels, _TICK) + 0.03 + _line(_LABEL, y_title)
            # a y-axis title longer than the image is centred on it and reaches beyond it
            reach = (_text_width(y_title.split("\n"), _LABEL) - height) / 2
            above = max(above, reach + 0.03)
            below = max(below, reach + 0.03)
        bar = _BAR if self.scale != "probability" else 0.0
        # the x-axis title is centred on the image; the lettered title starts at its left edge
        lines = self.title.split("\n")
        title = _text_width([f"m   {lines[0]}", *lines[1:]], _TITLE)
        label = _text_width(x_title.split("\n"), _LABEL) / 2
        reach_left = max(width / 2 + left, label)
        reach_right = max(width / 2 + bar, title - width / 2, label)
        total = reach_left + reach_right + _GAP
        return _Geometry(
            width, height, left, above, below, bar, reach_left, total, above + height + below + _GAP
        )

    def image_height(self) -> float:
        rows, cols = self.dims
        if self.style == "strip":
            return 0.3 * self.zoom if self.long else self.cell()
        if self.height:
            return self.zoom * self.height
        height = rows * self.cell() * _aspect(rows, cols)
        if self.wide:  # every row is labelled: keep the labels apart
            height = max(height, rows * _line(_TICK))
        return height

    def x_title(self) -> str:
        cols = self.dims[1]
        return _wrap(_axis_label(self.cols, cols), cols * self.cell())

    def y_title(self) -> str:
        return _wrap(_axis_label(self.rows, self.dims[0]), self.image_height())

    def size(self) -> tuple[float, float]:
        """Estimated (width, height) in inches, labels and colour bar included."""
        geometry = self.geometry()
        return geometry.total_width, geometry.total_height


@dataclass(frozen=True)
class _Geometry:
    image_width: float
    image_height: float
    left: float
    above: float
    below: float
    bar: float
    reach_left: float  # inches from the slot's padded left edge to the image centre
    total_width: float
    total_height: float


@dataclass(frozen=True)
class _Scalars:
    items: tuple[tuple[str, float], ...]

    def size(self) -> tuple[float, float]:
        lines = _scalar_text(self).split("\n")
        return _text_width(lines, _TICK) + 0.3, len(lines) * _TICK * 1.5 / 72 + 0.4


@dataclass(frozen=True)
class _Note:
    lines: tuple[str, ...]
    colorbar: bool
    scalars: _Scalars | None = None

    def size(self) -> tuple[float, float]:
        if not self.lines:
            return 2.3, 0.6
        side = self.scalars.size()[1] if self.scalars else 0.0
        return WIDTH, max(0.6, 0.15 + len(self.lines) * _TICK * 1.4 / 72, side)


@dataclass(frozen=True)
class _Stack:
    """Wide panels stacked beside a large matrix."""

    panels: tuple[_Panel, ...]
    width: float

    def size(self) -> tuple[float, float]:
        return self.width, sum(p.size()[1] for p in self.panels)


_Item = _Panel | _Scalars | _Note | _Stack


@dataclass(frozen=True)
class _Row:
    items: tuple[_Item, ...]

    @property
    def height(self) -> float:
        return max(item.size()[1] for item in self.items)

    @property
    def width(self) -> float:
        return sum(item.size()[0] for item in self.items)


def colour_scale(kind: str, value: FloatArray) -> str:
    if kind == "probability":
        return "probability"
    if kind in ("preference", "weight") or float(np.min(value)) < 0:
        return "diverging"
    return "magnitude"


def _title(name: str, spec: GNNSpec, detail: str = "") -> str:
    head = f"{name} [{_shape(spec, name)}]"
    if not detail:
        lines = textwrap.wrap(_comment(spec, name), 34, break_on_hyphens=False)
        detail = "\n".join([*lines[:1], _short(" ".join(lines[1:]), 34)] if lines[1:] else lines)
    return f"{head}\n{detail}" if detail else head


def _tensor_panels(spec: GNNSpec, name: str) -> list[_Panel]:
    return [panel for view in tensor_views(spec, name) for panel in _view_panels(spec, view)]


def _view_panels(spec: GNNSpec, view: View) -> list[_Panel]:
    name, value, scale, axes = view.tensor, view.value, view.scale, view.axes
    if value.ndim == 1:
        return [
            _Panel(
                _title(name, spec, view.detail),
                value.reshape(1, -1),
                scale,
                Axis("", ("",)),
                axes[0],
                style="strip",
                annotate=value.size <= MAX_ANNOTATED,
            )
        ]
    if value.ndim == 2:
        annotate = _small(value) or (scale == "probability" and _graded(value))
        heading = _title(name, spec, view.detail)
        if value.shape[0] > 24 and value.shape[1] <= 24:  # tall: every column labelled
            image = value.shape[1] * _COLUMN
            return [_Panel(heading, value, scale, axes[0], axes[1], image=image, height=_TALL)]
        return [_Panel(heading, value, scale, axes[0], axes[1], annotate=annotate)]
    rows, cols, slices = axes
    count = value.shape[2]

    def title(text: str) -> str:
        return _title(name, spec, f"{view.detail}, {text}" if view.detail else text)

    if count == 1:
        return [_Panel(title("slice 0 (the only slice)"), value[:, :, 0], scale, rows, cols)]
    variable = slices.title.split(":")[0]
    shown = min(count, MAX_SLICES) + (count > MAX_SLICES)
    # wide slices (few rows, many columns) go two to a row, each with its own row labels
    wide = value.shape[0] <= _WIDE_ROWS and value.shape[1] > 24
    image = (WIDTH - 0.1) / shown - 0.55 if max(value.shape[:2]) > 24 else 0.0
    if wide:
        image = (WIDTH - 0.1) / 2 - 1.3
    panels = [
        _Panel(
            title(f"slice {variable} = {slices.labels[k]}"),
            value[:, :, k],
            scale,
            rows,
            cols,
            annotate=_small(value[:, :, k]),
            image=image,
            share_y=k > 0 and not wide,
        )
        for k in range(min(count, MAX_SLICES))
    ]
    if count > MAX_SLICES:
        panels.append(
            _Panel(
                title(f"sum over all {count} slices of {variable}"),
                value.sum(axis=2),
                "magnitude",
                rows,
                cols,
                image=image,
                share_y=not wide,
            )
        )
    return panels


def _small(value: FloatArray) -> bool:
    return max(value.shape) <= 8 and value.size <= 40


def _graded(value: FloatArray) -> bool:
    """A probability matrix up to 16 × 16 with entries other than 0 and 1 prints them."""
    return max(value.shape) <= 16 and not bool(np.all((value == 0.0) | (value == 1.0)))


# ------------------------------------------------------------------------ endgames


def endgame_summaries(spec: GNNSpec) -> list[View]:
    """Summaries of the digest-pinned tablebase sidecar behind an endgame's ``B_f0``.

    Each view is labelled as a sidecar summary: mean moves to mate of won
    White-to-move positions by Black king square × White piece square, the
    share won (only where the table has drawn White-to-move positions), mean
    moves to mate by defending-king square (a board), and the share of
    non-terminal states in which each legal-move slot is legal. Empty for a
    model without a sidecar.
    """
    material = _endgame_material(spec)
    if material is None:
        return []
    from gnn_chess.endgames.geometry import HALF, RAW_SIZE, decompose
    from gnn_chess.endgames.tablebase import read_sidecar, table_from_arrays

    arrays = read_sidecar(material, spec.binding("sidecar_sha256"))
    table = table_from_arrays(material, arrays)
    stm, _, bk, x = decompose(np.arange(RAW_SIZE, dtype=np.int64))
    white = table.legal & (stm == 0)
    won = white & (table.wdl == 1)
    mate_in = (table.dtm.astype(np.float64) + 1.0) / 2.0  # White to move: DTM = 2n - 1
    pair = bk * 64 + x
    counts = np.bincount(pair[won], minlength=64 * 64).astype(np.float64)
    totals = np.bincount(pair[won], weights=mate_in[won], minlength=64 * 64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_pair = np.where(counts > 0, totals / counts, np.nan).reshape(64, 64)
    squares = _square_names(64)
    piece = {"KQK": "queen", "KRK": "rook", "KPK": "pawn"}[material]
    sidecar = spec.binding("sidecar")
    king_axis = Axis("Black king square (a1…h8)", squares)
    piece_axis = Axis(f"White {piece} square (a1…h8)", squares)
    views = [
        View(
            "B_f0",
            mean_pair,
            (king_axis, piece_axis),
            "magnitude",
            heading="sidecar summary: mean moves\nto mate (won, White to move)",
        )
    ]
    legal_pairs = np.bincount(pair[white], minlength=64 * 64).astype(np.float64)
    if bool(np.any(white & (table.wdl == 0))):
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(legal_pairs > 0, counts / legal_pairs, np.nan).reshape(64, 64)
        views.append(
            View(
                "B_f0",
                share,
                (king_axis, piece_axis),
                "probability",
                heading="sidecar summary: share won\n(legal, White to move)",
            )
        )
    king_counts = np.bincount(bk[won], minlength=64).astype(np.float64)
    king_totals = np.bincount(bk[won], weights=mate_in[won], minlength=64)
    with np.errstate(invalid="ignore", divide="ignore"):
        by_king = np.where(king_counts > 0, king_totals / king_counts, np.nan)
    views.append(
        View(
            "B_f0",
            by_king.reshape(8, 8)[::-1],
            (Axis("rank", tuple("87654321")), Axis("file", tuple("abcdefgh"))),
            "magnitude",
            heading="sidecar summary: mean\nmoves to mate by\ndefending-king square",
            style="board",
        )
    )
    index = arrays["index"].astype(np.int64)
    moves = arrays["moves"].astype(np.int64)
    nonterminal = moves[(index < HALF) & (moves > 0)]
    slots = int(spec.model_parameters["num_actions"])
    legal_share = np.array([(nonterminal > u).mean() for u in range(slots)], dtype=np.float64)
    action = _action_of(spec, "B_f0", slots)
    views.append(
        View(
            "B_f0",
            legal_share,
            (var_axis(spec, action, slots),),
            "probability",
            detail=(
                f"summary from {sidecar}: share of the {nonterminal.size}\n"
                "non-terminal states where slot u is legal (else FORFEIT)"
            ),
        )
    )
    return views


def _endgame_panels(spec: GNNSpec) -> list[_Panel]:
    """The sidecar summaries as panels: the maps share one row, the slot shares a strip."""
    views = endgame_summaries(spec)
    maps = [view for view in views if view.heading and view.style == "matrix"]
    map_width = 1.95 if len(maps) == 2 else 2.9
    board_width = 1.35 if len(maps) == 2 else 1.75
    panels: list[_Panel] = []
    for view in views:
        if not view.heading:
            panels.extend(replace(p, tensor=view.tensor) for p in _view_panels(spec, view))
            continue
        rows, cols = view.axes
        board = view.style == "board"
        panels.append(
            _Panel(
                view.heading,
                view.value,
                view.scale,
                rows,
                cols,
                style=view.style,
                image=board_width if board else map_width,
                tensor=view.tensor,
            )
        )
    return panels


# ------------------------------------------------------------------------- layout


def _plan(spec: GNNSpec, zoom: float = 1.0) -> list[_Row]:
    """Rows of panels: matrices, long strips, short vectors and scalars, then the note."""
    blocks: list[list[_Panel]] = []  # the panels of one tensor stay on one row
    wide: list[_Panel] = []
    short: list[_Item] = []
    scalars: list[tuple[str, float]] = []
    missing: list[str] = []
    rows: list[_Row] = []
    if _endgame_material(spec) is not None:
        summary = [replace(p, zoom=zoom) for p in _endgame_panels(spec)]
        for _ in range(12):  # shrink the maps until their row fits the page width
            if _Row(tuple(p for p in summary if p.style != "strip")).width <= WIDTH - 0.05:
                break
            summary = [replace(p, image=0.96 * p.image) if p.image else p for p in summary]
        rows.append(_Row(tuple(p for p in summary if p.style != "strip")))
        for panel in summary:
            if panel.style == "strip":
                (wide if panel.long else short).append(panel)
    for name in declared_tensors(spec):
        drawn, _ = treatment(spec, name)
        if drawn == "not drawn":
            text = _comment(spec, name) or "no inline value"
            missing.append(f"{name} [{_shape(spec, name)}]: {text}")
            continue
        if drawn == "summary":
            continue
        if name in spec.parameters and spec.tensor(name).size == 1:
            value = float(spec.tensor(name).reshape(-1)[0])
            scalars.append((f"{name} [{_shape(spec, name)}]", value))
            continue
        panels = [replace(p, zoom=zoom, tensor=name) for p in _tensor_panels(spec, name)]
        first = panels[0]
        if all(panel.long or panel.wide for panel in panels):
            wide.extend(panels)
        elif len(panels) == 1 and first.style == "strip":
            short.append(first)
        else:
            blocks.append(panels)
    matrix_rows = _pack([list(block) for block in blocks])
    for i, row in enumerate(matrix_rows):
        free = WIDTH - row.width
        if wide and free >= 3.0 and row.height >= 2.5:
            stack: list[_Panel] = []
            while wide and sum(p.size()[1] for p in [*stack, wide[0]]) <= row.height + 0.05:
                stack.append(wide.pop(0))
            if stack:
                matrix_rows[i] = _Row((*row.items, _Stack(tuple(stack), free)))
    if scalars and not missing:
        short.append(_Scalars(tuple(scalars)))
    # vectors continue the last matrix row when they fit there (next fit)
    orders = ([*wide, *short], [*short, *wide])
    packed = [_fill(order, matrix_rows) for order in orders]
    rows.extend(min(packed, key=lambda option: sum(row.height for row in option)))
    probability = any(
        isinstance(item, _Panel | _Stack) and _has_probability(item)
        for row in rows
        for item in row.items
    )
    if missing:
        lines = ("Declared without inline values (not drawn):", *missing)
        box = _Scalars(tuple(scalars)) if scalars else None
        rows.append(_Row((_Note(lines, probability, box),)))
    elif probability:
        legend = _Note((), True)
        if rows and rows[-1].width + legend.size()[0] <= WIDTH:
            rows[-1] = _Row((*rows[-1].items, legend))
        else:
            rows.append(_Row((legend,)))
    return rows


def _has_probability(item: _Panel | _Stack) -> bool:
    panels = item.panels if isinstance(item, _Stack) else (item,)
    return any(panel.scale == "probability" for panel in panels)


def _pack(blocks: Sequence[Sequence[_Item]], before: Sequence[_Row] = ()) -> list[_Row]:
    """Fill rows left to right, continuing the last of ``before``; blocks never split."""
    rows: list[_Row] = list(before[:-1])
    current: list[_Item] = list(before[-1].items) if before else []
    for block in blocks:
        width = sum(item.size()[0] for item in block)
        if current and sum(item.size()[0] for item in current) + width > WIDTH - 0.05:
            rows.append(_Row(tuple(current)))
            current = []
        current.extend(block)
    if current:
        rows.append(_Row(tuple(current)))
    return rows


def _fill(items: Sequence[_Item], before: Sequence[_Row]) -> list[_Row]:
    """Place each vector in the first row with room for it (first fit), else a new row."""
    rows = [list(row.items) for row in before]
    for item in items:
        width = item.size()[0]
        for row in rows:
            if sum(other.size()[0] for other in row) + width <= WIDTH - 0.05:
                row.append(item)
                break
        else:
            rows.append([item])
    return [_Row(tuple(row)) for row in rows]


# ------------------------------------------------------------------------ drawing


def colour_range(scale: str, value: FloatArray) -> tuple[float, float]:
    """The values at the ends of a colour scale: 0–1 for probabilities, ±max|v| for the
    diverging scale (centred at zero), zero to the maximum otherwise (``NaN`` ignored)."""
    finite = value[np.isfinite(value)]
    if scale == "probability":
        return 0.0, 1.0
    if scale == "diverging":
        bound = float(np.max(np.abs(finite))) if finite.size else 1.0
        bound = bound or 1.0
        return -bound, bound
    top = float(np.max(finite)) if finite.size else 1.0
    return 0.0, top or 1.0


def _norm(panel: _Panel) -> tuple[str, float, float]:
    return COLOUR_MAPS[panel.scale], *colour_range(panel.scale, panel.data)


def _ticks(axis: Axis, n: int, length: float = 3.0) -> tuple[list[int], list[str]]:
    """Every label on short axes; on long ones a regular stride leaving at least 0.2 in
    between ticks on an axis ``length`` inches long (named entries go to the title)."""
    if n <= 24:
        return list(range(n)), list(axis.labels)
    room = min(10, max(3, int(length / 0.2)))
    strides = (2, 4, 5, 8, 10, 20, 40, 80)
    stride = 8 if n in (64, 65) else next(s for s in strides if n / s <= room)
    positions = list(range(0, n, stride))
    labels = [
        axis.labels[i] if len(axis.labels[i]) <= 6 and not axis.labels[i].isalpha() else str(i)
        for i in positions
    ]
    return positions, labels


def _rotated(labels: Sequence[str], spacing: float) -> bool:
    """Vertical tick labels when the widest label does not fit its spacing (inches)."""
    return _text_width(labels, _TICK) > 0.9 * spacing


@cache
def _measure(text: str, size: float) -> float:
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    pyplot()  # the house style decides the font
    measure = TextToPath().get_text_width_height_descent
    font = FontProperties(size=size)
    return max(float(measure(line, font, ismath=False)[0]) for line in text.split("\n")) / 72.0


def _text_width(texts: Sequence[str], size: float) -> float:
    """Width in inches of the widest of ``texts`` at ``size`` points."""
    return max((_measure(text, size) for text in texts), default=0.0)


def _line(size: float, text: str = "") -> float:
    """Height in inches of ``text`` (one line when empty) at ``size`` points."""
    return (text.count("\n") + 1) * size * 1.25 / 72.0


def _axis_label(axis: Axis, n: int) -> str:
    """The axis title; on long axes, the named entries (e.g. absorbing states) by index."""
    named = [(i, label) for i, label in enumerate(axis.labels) if label.isalpha()]
    if n <= 24 or not named:
        return axis.title
    first, last = named[0][0], named[-1][0]
    if last - first == len(named) - 1 and len(named) > 1:
        where = f"{first}–{last}"
    else:
        where = ", ".join(str(i) for i, _ in named)
    return f"{axis.title}\n{where}: {', '.join(label for _, label in named)}"


def _wrap(title: str, length: float) -> str:
    """Wrap an axis title to the length of its axis (inches), at least 16 characters a line."""
    lines: list[str] = []
    for line in title.split("\n"):
        width = len(line)
        while (
            width > 16
            and _measure(textwrap.fill(line, width, break_on_hyphens=False), _LABEL)
            > max(length, 0.9) + 0.25
        ):
            width -= 2
        lines.append(textwrap.fill(line, width, break_on_hyphens=False))
    return "\n".join(lines)


def _aspect(rows: int, cols: int) -> float:
    """Square cells, except that very wide matrices get taller cells (at most 3:1)."""
    return float(min(max(cols / (6.0 * rows), 1.0), 3.0))


def _draw_panel(fig: Any, panel: _Panel, letter: str, x: float, top: float, width: float) -> Any:
    """Draw ``panel`` in the slot of ``width`` inches whose top-left corner is (x, top)."""
    plt = pyplot()
    page_width, page_height = fig.get_size_inches()
    g = panel.geometry()
    x0 = x + (width - g.total_width) / 2 + _GAP / 2 + g.reach_left - g.image_width / 2
    y0 = top - _GAP / 2 - g.above - g.image_height
    ax = fig.add_axes(
        (
            x0 / page_width,
            y0 / page_height,
            g.image_width / page_width,
            g.image_height / page_height,
        )
    )
    cmap_name, low, high = _norm(panel)
    cmap = plt.get_cmap(cmap_name).with_extremes(bad=_MISSING)
    rows, cols = panel.data.shape
    image = ax.imshow(
        np.ma.masked_invalid(panel.data),
        cmap=cmap,
        vmin=low,
        vmax=high,
        interpolation="nearest",
        aspect="auto",
    )
    heading = style.panel(ax, letter, panel.title, fontsize=_TITLE)
    positions, labels = _ticks(panel.cols, cols, g.image_width)
    rotation = 90 if _rotated(labels, g.image_width / len(labels)) else 0
    ax.set_xticks(positions, labels, fontsize=_TICK, rotation=rotation)
    ax.set_xlabel(panel.x_title(), fontsize=_LABEL)
    if panel.style == "strip":
        ax.set_yticks([])
    elif panel.share_y:
        ax.set_yticks(_ticks(panel.rows, rows, g.image_height)[0], [])
    else:
        positions, labels = _ticks(panel.rows, rows, g.image_height)
        ax.set_yticks(positions, labels, fontsize=_TICK)
        ax.set_ylabel(panel.y_title(), fontsize=_LABEL)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
    if max(rows, cols) <= 24:
        ax.set_xticks(np.arange(-0.5, cols, 1.0), minor=True)
        ax.set_yticks(np.arange(-0.5, rows, 1.0), minor=True)
        line = _CELL_LINE if panel.scale == "probability" else "white"
        ax.grid(which="minor", color=line, lw=0.4)
        ax.tick_params(which="minor", length=0)
    if panel.annotate:
        labels = [_fmt(float(value)) for value in panel.data.flat if np.isfinite(value)]
        readable = (
            _text_width(labels, style.LABEL_SIZE) + 0.02 <= g.image_width / cols
            and _line(style.LABEL_SIZE) <= g.image_height / rows
        )
        value_size = style.LABEL_SIZE if readable else panel.text_size
        for (i, j), value in np.ndenumerate(panel.data):
            if not np.isfinite(value) or (panel.scale == "probability" and value == 0):
                continue
            ax.text(
                j,
                i,
                _fmt(float(value)),
                ha="center",
                va="center",
                fontsize=value_size,
                color=style.contrast_text(cmap(image.norm(value))[:3]),
            )
    if panel.long and float(np.ptp(panel.data)) == 0.0:
        ax.text(
            (cols - 1) / 2,
            0,
            f"all {cols} values = {_fmt(float(panel.data[0, 0]))}",
            ha="center",
            va="center",
            fontsize=_TICK,
        )
    if panel.scale != "probability":
        cax = fig.add_axes(
            (
                (x0 + g.image_width + 0.05) / page_width,
                y0 / page_height,
                0.07 / page_width,
                g.image_height / page_height,
            )
        )
        bar = fig.colorbar(image, cax=cax)
        bar.ax.tick_params(labelsize=_TICK, length=1.5, pad=1)
        bar.outline.set_linewidth(0.4)
        if g.image_height < 0.6:
            bar.locator = plt.MaxNLocator(3)
            bar.update_ticks()
    return heading


def _scalar_text(scalars: _Scalars) -> str:
    return "scalars\n" + "\n".join(f"{name} = {_fmt(value)}" for name, value in scalars.items)


_SCALAR_BOX = {"boxstyle": "round,pad=0.4", "facecolor": "#F4F4F4", "edgecolor": style.GREY}


def _draw_scalars(fig: Any, scalars: _Scalars, x: float, top: float) -> None:
    page_width, page_height = fig.get_size_inches()
    fig.text(
        (x + 0.06) / page_width,
        (top - 0.1) / page_height,
        _scalar_text(scalars),
        ha="left",
        va="top",
        fontsize=_TICK,
        linespacing=1.5,
        bbox=_SCALAR_BOX,
    )


def _draw_note(fig: Any, note: _Note, x: float, top: float) -> None:
    page_width, page_height = fig.get_size_inches()
    if note.lines:
        fig.text(
            (x + 0.02) / page_width,
            (top - 0.06) / page_height,
            "\n".join(note.lines),
            ha="left",
            va="top",
            fontsize=_TICK,
            linespacing=1.4,
        )
    text = _text_width(note.lines, _TICK) + 0.25 if note.lines else 0.0
    if note.scalars is not None:
        _draw_scalars(fig, note.scalars, x + text, top)
        text += note.scalars.size()[0] + 0.1
    if note.colorbar:
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize

        left = x + max(text, 0.15)
        width = min(1.8, WIDTH - left - 0.15)
        cax = fig.add_axes(
            (left / page_width, (top - 0.24) / page_height, width / page_width, 0.09 / page_height)
        )
        mappable = ScalarMappable(norm=Normalize(0.0, 1.0), cmap=_SEQUENTIAL)
        bar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
        bar.set_label("probability panels (fixed 0–1)", fontsize=_TICK, labelpad=1)
        bar.ax.tick_params(labelsize=_TICK, length=1.5, pad=1)
        bar.outline.set_linewidth(0.4)


_HEADER = 0.04  # inches above the first row (no in-figure title: the caption names the model)


def _letters(count: int) -> list[str]:
    """Panel letters a, b, …, z, aa, ab, … in reading order."""
    letters = list(_LETTERS)
    while len(letters) < count:
        letters += [a + b for a in _LETTERS for b in _LETTERS]
    return letters[:count]


def _panels_of(rows: Sequence[_Row]) -> list[_Panel]:
    """Every panel in reading order: row by row, left to right, stacks top to bottom."""
    found: list[_Panel] = []
    for row in rows:
        for item in row.items:
            if isinstance(item, _Panel):
                found.append(item)
            elif isinstance(item, _Stack):
                found.extend(item.panels)
    return found


@dataclass(frozen=True)
class _Layout:
    """A model's figure: one page, or parts when one page cannot hold it legibly."""

    model: str
    parts: tuple[tuple[_Row, ...], ...]

    def files(self) -> list[str]:
        if len(self.parts) == 1:
            return [f"matrices_{self.model}.png"]
        return [f"matrices_{self.model}_part{k + 1}.png" for k in range(len(self.parts))]

    def lettered(self) -> list[tuple[int, _Panel, str]]:
        """(part, panel, letter) for every panel, lettered continuously across parts."""
        panels = [(k, panel) for k, part in enumerate(self.parts) for panel in _panels_of(part)]
        letters = _letters(len(panels))
        return [(k, panel, letters[i]) for i, (k, panel) in enumerate(panels)]


def _height(rows: Sequence[_Row]) -> float:
    return sum(row.height for row in rows) + _HEADER


@cache
def _layout(model: str) -> _Layout:
    """One page at the largest cell scale that fits; else the fewest balanced parts."""
    from gnn_chess.models import load

    spec = load(model)
    plans = [_plan(spec, zoom) for zoom in _ZOOMS]
    for rows in plans:
        if _height(rows) <= MAX_HEIGHT:
            return _Layout(model, (tuple(rows),))
    for count in range(2, 5):
        for rows in plans:
            parts = _split(rows, count)
            if parts is not None:
                return _Layout(model, parts)
    raise ValueError(f"{model}: no layout fits {MAX_HEIGHT} in pages")


def _split(rows: Sequence[_Row], count: int) -> tuple[tuple[_Row, ...], ...] | None:
    """Split rows into ``count`` consecutive parts with the smallest tallest part, if any fits."""
    best: tuple[float, tuple[tuple[_Row, ...], ...]] | None = None
    for cuts in itertools.combinations(range(1, len(rows)), count - 1):
        bounds = (0, *cuts, len(rows))
        parts = tuple(tuple(rows[a:b]) for a, b in itertools.pairwise(bounds))
        tallest = max(_height(part) for part in parts)
        if tallest <= MAX_HEIGHT and (best is None or tallest < best[0]):
            best = (tallest, parts)
    return None if best is None else best[1]


def _render(layout: _Layout, out: Path) -> list[Path]:
    letters = {id(panel): letter for _, panel, letter in layout.lettered()}
    paths: list[Path] = []
    for rows, name in zip(layout.parts, layout.files(), strict=True):
        total = _height(rows)
        if total > MAX_HEIGHT:
            raise ValueError(f"{name}: a single row is {total:.2f} in tall (limit {MAX_HEIGHT})")
        fig = pyplot().figure(figsize=(WIDTH, total))
        top = total - _HEADER
        for row in rows:
            x = 0.0
            for item in row.items:
                width = item.size()[0]
                if isinstance(item, _Panel):
                    _draw_panel(fig, item, letters[id(item)], x, top, width)
                elif isinstance(item, _Stack):
                    inner = top
                    for panel in item.panels:
                        _draw_panel(fig, panel, letters[id(panel)], x, inner, width)
                        inner -= panel.size()[1]
                elif isinstance(item, _Scalars):
                    _draw_scalars(fig, item, x, top)
                else:
                    _draw_note(fig, item, x, top)
                x += width
            top -= row.height
        paths.append(style.save(fig, out, name))
    return paths


def build_matrices(model: str, out: Path) -> list[Path]:
    """Draw every declared tensor of one packaged model into ``matrices_<model>.png``."""
    return _render(_layout(model), out)


def _builder(model: str) -> Builder:
    def build(results: dict[str, Any], out: Path) -> list[Path]:
        return build_matrices(model, out)

    return build


def _caption(model: str, entry: dict[str, Any]) -> str:
    summary = (
        " The tablebase sidecar behind the derived transitions is summarised (labelled)."
        if "T-B" in str(entry.get("tier", ""))
        else ""
    )
    listed = "tensors without inline values are listed"
    if entry.get("family") in POSITION_TENSORS:
        listed = (
            "the tensors recomputed from the observed king and rook squares are drawn at one "
            "stated position, the start of E8's first game, named in each panel title"
        )
    return (
        f"Every tensor declared by {entry['file']} (family {entry['family']}, tier "
        f"{entry['tier']}), one lettered heatmap panel per tensor or slice, titled with its "
        "GNN name and shape: probabilities on a fixed 0–1 scale, preferences and weights on a "
        f"diverging scale centred at zero; {listed}.{summary}"
    )


def _figures() -> tuple[Figure, ...]:
    from gnn_chess.models import manifest

    entries = manifest()["models"]
    return tuple(
        Figure(f"matrices_{model}", _caption(model, entries[model]), _builder(model))
        for model in sorted(entries)
    )


FIGURES = _figures()
