"""Bind parsed GNN documents to runtime models (GNN is canonical: values come from the file).

Each ``bind_*`` function takes a :class:`~gnn_chess.gnn.spec.GNNSpec` produced by
the pinned upstream parser and returns the runtime object the agents use. The
``check_*`` functions are the drift guards: they compare the GNN declaration
with the code that implements it, field by field, across that boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gnn_chess.aif.opponent import OpponentTypes
from gnn_chess.aif.planner import FullBoardParams
from gnn_chess.encode.features import FEATURE_NAMES
from gnn_chess.encode.square_factor import (
    CASTLING_SIZE,
    CLOCK_BINS,
    EP_VALUES,
    FACTOR_SIZES,
    SIDE_VALUES,
    SQUARE_VALUES,
    SQUARES,
)
from gnn_chess.generate.hexapawn import ABSORBING, COLOR_NAMES, OUTCOMES, HexapawnModel
from gnn_chess.gnn.spec import GNNSpec, GNNSpecError
from gnn_chess.oracle.interface import oracle_hash
from gnn_chess.oracle.perft import REFERENCE_PERFT
from gnn_chess.variants import hexapawn as hx

FloatArray = NDArray[np.float64]
B_ORDERS = {
    "next_state_previous_state_action": (0, 1, 2),
    "action_next_state_previous_state": (1, 2, 0),
}


def canonical_b(spec: GNNSpec, name: str) -> FloatArray:
    """Return ``B`` as ``[next, previous, action]`` using the declared tensor order."""
    order = str(spec.model_parameters.get("b_tensor_order", "next_state_previous_state_action"))
    if order not in B_ORDERS:
        raise GNNSpecError(f"unsupported b_tensor_order {order!r}")
    tensor = np.transpose(spec.tensor(name), B_ORDERS[order])
    if not np.allclose(tensor.sum(axis=0), 1.0, atol=1e-9):
        raise GNNSpecError(f"{name} is not column-stochastic over next states")
    return tensor


def _require_family(spec: GNNSpec, *families: str) -> None:
    if spec.binding("family") not in families:
        raise GNNSpecError(f"{spec.path}: family {spec.binding('family')} not in {families}")


# ----------------------------------------------------------------------------- M0


def _state_from_key(key: str) -> hx.HexState:
    cells, side = key.split("/")
    if len(cells) != 9 or side not in ("w", "b") or set(cells) - set(".PB"):
        raise GNNSpecError(f"malformed Hexapawn state label {key!r}")
    return hx.HexState(tuple(".PB".index(c) for c in cells), 0 if side == "w" else 1)


def bind_hexapawn(spec: GNNSpec) -> HexapawnModel:
    """Build the M0 runtime model from the parsed document's tensors and labels."""
    _require_family(spec, "M0")
    labels = spec.binding_list("states")
    if labels[-3:] != ABSORBING:
        raise GNNSpecError("Hexapawn states must end with WIN, LOSS, FORFEIT")
    states = tuple(_state_from_key(key) for key in labels[:-3])
    agent = COLOR_NAMES.index(spec.binding("focal_color"))
    if any(state.turn != agent for state in states):
        raise GNNSpecError("every decision state must have the focal colour to move")
    if spec.binding_list("outcomes") != OUTCOMES:
        raise GNNSpecError("unexpected outcome labels")
    B = canonical_b(spec, "B_f0")
    n, _, k = B.shape
    if n != len(labels):
        raise GNNSpecError("B_f0 size disagrees with chess:states")
    mask = np.ones((n, k), dtype=bool)
    for i, state in enumerate(states):
        mask[i] = np.arange(k) < len(hx.legal_moves(state))
    horizon = spec.time_horizon
    if horizon is None:
        raise GNNSpecError("M0 needs an integer ModelTimeHorizon")
    return HexapawnModel(
        agent=agent,
        labels=labels,
        states=states,
        A_m0=spec.tensor("A_m0"),
        A_m1=spec.tensor("A_m1"),
        B_f0=B,
        C_m0=spec.tensor("C_m0"),
        C_m1=spec.tensor("C_m1"),
        D_f0=spec.tensor("D_f0"),
        E=spec.tensor("E"),
        legal_mask=mask,
        horizon=horizon,
        opponent=spec.binding("opponent_policy"),
        index={state: i for i, state in enumerate(states)},
    )


# ------------------------------------------------------------------- strategic


@dataclass(frozen=True)
class StrategicModel:
    """The Appendix A three-state regime model in canonical orientation."""

    A: FloatArray
    B: FloatArray
    C: FloatArray
    D: FloatArray
    E: FloatArray
    states: tuple[str, ...]
    observations: tuple[str, ...]
    actions: tuple[str, ...]


def bind_strategic(spec: GNNSpec) -> StrategicModel:
    _require_family(spec, "strategic_exemplar")
    A = spec.tensor("A")
    if not np.allclose(A.sum(axis=0), 1.0):
        raise GNNSpecError("A is not column-stochastic")
    return StrategicModel(
        A=A,
        B=canonical_b(spec, "B"),
        C=spec.tensor("C"),
        D=spec.tensor("D"),
        E=spec.tensor("E"),
        states=spec.binding_list("states"),
        observations=spec.binding_list("observations"),
        actions=spec.binding_list("actions"),
    )


# ------------------------------------------------------------------ full board


def bind_full_board(spec: GNNSpec, **overrides: int) -> FullBoardParams:
    """Build planner parameters from the parsed full-board document."""
    _require_family(spec, "M5+M6")
    return bind_full_board_params(spec, overrides=overrides)


def _included(spec: GNNSpec, key: str) -> bool:
    value = str(spec.model_parameters.get(key, "included"))
    if value not in ("included", "excluded"):
        raise GNNSpecError(f"{key} must be included or excluded, not {value!r}")
    return value == "included"


def bind_full_board_params(
    spec: GNNSpec,
    *,
    types: OpponentTypes | None = None,
    overrides: dict[str, int] | None = None,
) -> FullBoardParams:
    """Bind any document with the full-board structure (M5+M6 and its extensions).

    ``types`` lets an extension family (e.g. M11's theory-of-mind types) supply
    its own opponent-type object built from the same declared tensors.
    """
    names = spec.binding_list("opponent_types")
    if types is None:
        types = OpponentTypes(names, spec.tensor("beta_opp"), spec.tensor("W_opp"))
    planner = {
        key: int(spec.model_parameters[key])
        for key in ("horizon_plies", "beam_width", "reply_beam", "candidate_limit")
    }
    unknown = set(overrides or {}) - set(planner)
    if unknown:
        raise ValueError(f"not planner hints: {sorted(unknown)}")
    planner.update(overrides or {})
    return FullBoardParams(
        A_sq=spec.tensor("A_sq"),
        C_out=spec.tensor("C_m69"),
        eval_bins=spec.tensor("eval_bins"),
        C_eval=spec.tensor("C_m70"),
        include_state_information=_included(spec, "state_information_gain"),
        include_parameter_information=_included(spec, "parameter_information_gain"),
        W_eval=spec.tensor("W_eval"),
        k_eval=float(spec.tensor("k_eval")[0]),
        draw_band=float(spec.tensor("draw_band")[0]),
        gamma=float(spec.tensor("gamma")[0]),
        types=types,
        D_type=spec.tensor("D_f68"),
        horizon_plies=planner["horizon_plies"],
        beam_width=planner["beam_width"],
        reply_beam=planner["reply_beam"],
        candidate_limit=planner["candidate_limit"],
    )


def check_full_board(spec: GNNSpec) -> list[str]:
    """Cross-boundary conformance: declaration vs encoder, features and oracle."""
    problems: list[str] = []
    for i, (name, size) in enumerate(FACTOR_SIZES):
        variable = spec.variables.get(f"s_f{i}")
        if variable is None or variable.dimensions[0] != size:
            problems.append(f"s_f{i} ({name}) must have {size} values")
    expected_aux = {64: len(SIDE_VALUES), 65: CASTLING_SIZE, 66: len(EP_VALUES), 67: CLOCK_BINS}
    for index, size in expected_aux.items():
        variable = spec.variables.get(f"o_m{index}")
        if variable is None or variable.dimensions[0] != size:
            problems.append(f"o_m{index} must have {size} values")
    if spec.binding_list("squares") != SQUARES:
        problems.append("chess:squares disagrees with the encoder")
    if spec.binding_list("square_values") != SQUARE_VALUES:
        problems.append("chess:square_values disagrees with the encoder")
    if spec.binding_list("en_passant_values") != EP_VALUES:
        problems.append("chess:en_passant_values disagrees with the encoder")
    if spec.binding_list("features") != FEATURE_NAMES:
        problems.append("chess:features disagrees with gnn_chess.encode.features")
    if spec.binding("rules_oracle_hash") != oracle_hash():
        problems.append("chess:rules_oracle_hash disagrees with the installed oracle sources")
    perft = tuple(int(x) for x in spec.binding_list("perft"))
    if perft != REFERENCE_PERFT["initial"][1]:
        problems.append("chess:perft disagrees with the reference perft counts")
    k = len(spec.binding_list("opponent_types"))
    if spec.tensor("W_opp").shape != (k, len(FEATURE_NAMES)):
        problems.append("W_opp must be [opponent types, features]")
    for name in ("A_sq", "A_m64", "A_m65", "A_m66", "A_m67", "A_m69"):
        if not np.allclose(spec.tensor(name).sum(axis=0), 1.0):
            problems.append(f"{name} is not column-stochastic")
    for name in ("B_f68", "B_f69"):
        try:
            canonical_b(spec, name)
        except GNNSpecError as exc:
            problems.append(str(exc))
    if not np.isclose(spec.tensor("D_f68").sum(), 1.0):
        problems.append("D_f68 is not a distribution")
    return problems


# ------------------------------------------------------------- family checks
# Registered with gnn_chess.gnn.families; scripts/validate_gnn_spec.py runs them.

from gnn_chess.gnn.families import register  # noqa: E402


@register("M0")
def conformance_m0(spec: GNNSpec) -> list[str]:
    """Every parsed M0 tensor equals the tensor re-derived from the Hexapawn oracle."""
    from gnn_chess.generate.hexapawn import derive

    model = bind_hexapawn(spec)
    reference = derive(model.agent)
    problems = [
        f"{name} differs from the oracle-derived tensor"
        for name in ("A_m0", "A_m1", "B_f0", "C_m0", "C_m1", "D_f0", "E", "legal_mask")
        if not np.array_equal(getattr(model, name), getattr(reference, name))
    ]
    if model.labels != reference.labels or model.horizon != reference.horizon:
        problems.append("state labels or horizon differ from the oracle")
    return problems


@register("M5+M6")
def conformance_full_board(spec: GNNSpec) -> list[str]:
    problems = check_full_board(spec)
    bind_full_board(spec)
    return problems


@register("strategic_exemplar")
def conformance_strategic(spec: GNNSpec) -> list[str]:
    bind_strategic(spec)
    return []
