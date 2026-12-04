"""Binding and conformance for the minichess (M1) and learning (M12) documents."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gnn_chess.aif.opponent import OpponentTypes
from gnn_chess.aif.planner import FullBoardParams
from gnn_chess.encode.square_factor import SQUARE_VALUES
from gnn_chess.gnn.families import register
from gnn_chess.gnn.spec import GNNSpec, GNNSpecError
from gnn_chess.variants import minichess as mc


def _variant(spec: GNNSpec) -> mc.Variant:
    name = spec.binding("variant")
    for variant in (mc.GARDNER,):
        if variant.name == name:
            return variant
    raise GNNSpecError(f"unknown minichess variant {name!r}")


def bind_minichess(spec: GNNSpec, **overrides: int) -> tuple[FullBoardParams, mc.Variant]:
    """Planner parameters and rule variant from a parsed M1 document."""
    if spec.binding("family") != "M1":
        raise GNNSpecError(f"{spec.path}: not an M1 document")
    variant = _variant(spec)
    n = variant.squares
    opp, out, ev = n + 2, n + 3, n + 4
    types = OpponentTypes(
        spec.binding_list("opponent_types"), spec.tensor("beta_opp"), spec.tensor("W_opp")
    )
    planner = {
        key: int(spec.model_parameters[key])
        for key in ("horizon_plies", "beam_width", "reply_beam", "candidate_limit")
    }
    planner.update(overrides)
    state_information = str(spec.model_parameters.get("state_information_gain", "included"))
    params = FullBoardParams(
        A_sq=spec.tensor("A_sq"),
        C_out=spec.tensor(f"C_m{out}"),
        eval_bins=spec.tensor("eval_bins"),
        C_eval=spec.tensor(f"C_m{ev}"),
        W_eval=spec.tensor("W_eval"),
        k_eval=float(spec.tensor("k_eval")[0]),
        draw_band=float(spec.tensor("draw_band")[0]),
        gamma=float(spec.tensor("gamma")[0]),
        types=types,
        D_type=spec.tensor(f"D_f{opp}"),
        include_state_information=state_information == "included",
        horizon_plies=planner["horizon_plies"],
        beam_width=planner["beam_width"],
        reply_beam=planner["reply_beam"],
        candidate_limit=planner["candidate_limit"],
    )
    return params, variant


@register("M1")
def conformance_minichess(spec: GNNSpec) -> list[str]:
    """Declaration vs engine: geometry, labels, features, rules digest, perft."""
    from gnn_chess.generate.minichess import CLOCK_BINS, rules_hash

    problems: list[str] = []
    params, variant = bind_minichess(spec)
    n = variant.squares
    if spec.binding("board") != f"{variant.width}x{variant.height}":
        problems.append("chess:board disagrees with the engine variant")
    if spec.binding("start_fen") != variant.start_fen:
        problems.append("chess:start_fen disagrees with the engine variant")
    names = tuple(mc.square_name(variant, sq) for sq in range(n))
    if spec.binding_list("squares") != names:
        problems.append("chess:squares disagrees with the engine")
    if spec.binding_list("square_values") != SQUARE_VALUES:
        problems.append("chess:square_values disagrees with the encoder")
    for i in range(n):
        v = spec.variables.get(f"s_f{i}")
        if v is None or v.dimensions[0] != len(SQUARE_VALUES):
            problems.append(f"s_f{i} must have {len(SQUARE_VALUES)} values")
    if spec.variables[f"s_f{n}"].dimensions[0] != 2:
        problems.append("side-to-move factor must have 2 values")
    if spec.variables[f"s_f{n + 1}"].dimensions[0] != CLOCK_BINS:
        problems.append(f"clock factor must have {CLOCK_BINS} values")
    if spec.binding_list("features") != mc.FEATURE_NAMES:
        problems.append("chess:features disagrees with gnn_chess.variants.minichess")
    if params.types.weights.shape != (len(params.types.names), len(mc.FEATURE_NAMES)):
        problems.append("W_opp must be [opponent types, features]")
    if spec.binding("rules_oracle_hash") != rules_hash():
        problems.append("chess:rules_oracle_hash disagrees with the installed engine sources")
    declared = tuple(int(x) for x in spec.binding_list("perft"))
    start = mc.start(variant)
    measured = tuple(mc.perft(start, depth) for depth in range(1, min(len(declared), 3) + 1))
    if declared[: len(measured)] != measured:
        problems.append(f"chess:perft {declared} disagrees with the engine {measured}")
    for name in ("A_sq", f"A_m{n}", f"A_m{n + 1}", f"A_m{n + 3}"):
        if not np.allclose(spec.tensor(name).sum(axis=0), 1.0):
            problems.append(f"{name} is not column-stochastic")
    return problems


# --------------------------------------------------------------------- M12


@dataclass(frozen=True)
class LearningConfig:
    """Declared learning settings of the M12 document."""

    type_names: tuple[str, ...]
    W_opp: np.ndarray
    beta_prior: np.ndarray
    beta_bounds: tuple[float, float]
    habit_alpha: float
    opening_plies: int
    bootstrap_samples: int
    calibration_bins: int


def bind_learning(spec: GNNSpec) -> LearningConfig:
    if spec.binding("family") != "M12":
        raise GNNSpecError(f"{spec.path}: not an M12 document")
    bounds = spec.tensor("beta_bounds")
    return LearningConfig(
        type_names=spec.binding_list("opponent_types"),
        W_opp=spec.tensor("W_opp"),
        beta_prior=spec.tensor("beta_prior"),
        beta_bounds=(float(bounds[0]), float(bounds[1])),
        habit_alpha=float(spec.tensor("e_alpha")[0]),
        opening_plies=int(spec.model_parameters["opening_plies"]),
        bootstrap_samples=int(spec.model_parameters["bootstrap_samples"]),
        calibration_bins=int(spec.model_parameters["calibration_bins"]),
    )


@register("M12")
def conformance_learning(spec: GNNSpec) -> list[str]:
    """The learning document must describe the opponent model it fits (M6)."""
    from gnn_chess.encode.features import FEATURE_NAMES
    from gnn_chess.models import load

    problems: list[str] = []
    config = bind_learning(spec)
    full = load("full_board_m5")
    if config.type_names != full.binding_list("opponent_types"):
        problems.append("opponent types differ from the full-board model")
    if not np.array_equal(config.W_opp, full.tensor("W_opp")):
        problems.append("W_opp differs from the full-board model it learns for")
    if not np.array_equal(config.beta_prior, full.tensor("beta_opp")):
        problems.append("beta_prior must start from the full-board beta_opp")
    if spec.binding_list("features") != FEATURE_NAMES:
        problems.append("chess:features disagrees with gnn_chess.encode.features")
    low, high = config.beta_bounds
    if not 0.0 <= low < high:
        problems.append("beta_bounds must satisfy 0 <= low < high")
    if np.any(config.beta_prior < low) or np.any(config.beta_prior > high):
        problems.append("beta_prior lies outside beta_bounds")
    if config.habit_alpha <= 0:
        problems.append("e_alpha must be positive")
    if config.opening_plies < 1 or config.bootstrap_samples < 10 or config.calibration_bins < 2:
        problems.append("opening_plies, bootstrap_samples or calibration_bins out of range")
    return problems
