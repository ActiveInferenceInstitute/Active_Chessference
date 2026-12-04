"""Bindings and conformance checks for the cognition families (M7, M8, M11).

Each ``bind_*`` builds the runtime object from the parsed document (GNN is
canonical); each registered check compares the declaration with the code that
implements it: the calibration file and its estimator (M7), the level-2
observation thresholds, plan labels and feature list (M8), and the mirror type
against the agent's own evaluation (M11).
"""

from __future__ import annotations

import numpy as np

from gnn_chess.aif.agent import GNNChessAgent
from gnn_chess.aif.hierarchy import HierarchicalAgent, HierarchicalModel
from gnn_chess.aif.metareasoning import MetaModel, MetaReasoningAgent
from gnn_chess.aif.planner import FullBoardParams
from gnn_chess.aif.theory_of_mind import MirrorOpponentTypes
from gnn_chess.encode.features import FEATURE_NAMES
from gnn_chess.generate import cognition as gen
from gnn_chess.gnn.binding import bind_full_board_params, canonical_b, check_full_board
from gnn_chess.gnn.families import register
from gnn_chess.gnn.spec import GNNSpec, GNNSpecError


def _family(spec: GNNSpec, family: str) -> None:
    if spec.binding("family") != family:
        raise GNNSpecError(f"{spec.path}: expected family {family}, found {spec.binding('family')}")


def _stochastic(spec: GNNSpec, *names: str) -> list[str]:
    return [
        f"{name} is not column-stochastic"
        for name in names
        if not np.allclose(spec.tensor(name).sum(axis=0), 1.0)
    ]


# ---------------------------------------------------------------------------- M7


def bind_m7(spec: GNNSpec) -> MetaModel:
    _family(spec, "M7")
    mp = spec.model_parameters
    return MetaModel(
        A_gap=spec.tensor("A_m0"),
        A_deep=spec.tensor("A_m1"),
        D=spec.tensor("D_f0"),
        C_correct=spec.tensor("C_m2"),
        C_compute=spec.tensor("C_m3"),
        gap_thresholds=spec.tensor("gap_thresholds"),
        horizon_deep=int(mp["horizon_deep"]),
        deep_beam_width=int(mp["deep_beam_width"]),
        deep_reply_beam=int(mp["deep_reply_beam"]),
    )


@register("M7")
def conformance_m7(spec: GNNSpec) -> list[str]:
    bind_m7(spec)
    problems = _stochastic(spec, "A_m0", "A_m1")
    if spec.binding("calibration_sha256") != gen.calibration_digest():
        problems.append("chess:calibration_sha256 differs from the committed calibration file")
    expected = gen.m7_tensors(gen.load_calibration())
    for name in ("A_m0", "A_m1", "D_f0", "gap_thresholds"):
        if not np.array_equal(spec.tensor(name), expected[name]):
            problems.append(f"{name} differs from the calibration estimate")
    if spec.binding_list("states") != gen.RANK_LABELS:
        problems.append("chess:states differs from the rank bins in code")
    if spec.binding_list("controls") != gen.QUERY_CONTROLS:
        problems.append("chess:controls differs from the query controls in code")
    for key, value in gen.M7_PLANNER.items():
        if int(spec.model_parameters.get(key, -1)) != value:
            problems.append(f"ModelParameters {key} differs from the calibrated setting")
    return problems


# ---------------------------------------------------------------------------- M8


def bind_m8(spec: GNNSpec) -> HierarchicalModel:
    _family(spec, "M8")
    edges = tuple(int(x) for x in spec.binding_list("danger_edges"))
    if len(edges) != 2:
        raise GNNSpecError("chess:danger_edges needs two edges")
    events = tuple(
        e.strip() for e in str(spec.model_parameters.get("plan_update_events", "")).split(",")
    )
    return HierarchicalModel(
        situations=spec.binding_list("situations"),
        plans=spec.binding_list("plans"),
        A=(spec.tensor("A_m0"), spec.tensor("A_m1"), spec.tensor("A_m2")),
        C=(spec.tensor("C_m0"), spec.tensor("C_m1"), spec.tensor("C_m2")),
        B_situation=canonical_b(spec, "B_f0"),
        B_plan=canonical_b(spec, "B_f1"),
        D_situation=spec.tensor("D_f0"),
        D_plan=spec.tensor("D_f1"),
        E=spec.tensor("E"),
        W_plan=spec.tensor("W_plan"),
        gamma=float(spec.tensor("gamma_plan")[0]),
        update_plies=int(spec.model_parameters["plan_update_plies"]),
        update_events=tuple(e for e in events if e),
        endgame_below=float(spec.binding("phase_endgame_below")),
        opening_fullmoves=int(spec.binding("phase_opening_fullmoves")),
        material_margin=float(spec.binding("material_margin")),
        danger_edges=(edges[0], edges[1]),
    )


@register("M8")
def conformance_m8(spec: GNNSpec) -> list[str]:
    model = bind_m8(spec)
    problems = _stochastic(spec, "A_m0", "A_m1", "A_m2")
    checks = (
        ("situations", model.situations, gen.SITUATIONS),
        ("plans", model.plans, gen.PLANS),
        ("phase_values", spec.binding_list("phase_values"), gen.PHASE_VALUES),
        ("material_values", spec.binding_list("material_values"), gen.MATERIAL_VALUES),
        ("danger_values", spec.binding_list("danger_values"), gen.DANGER_VALUES),
        ("features", spec.binding_list("features"), FEATURE_NAMES),
    )
    problems += [f"chess:{key} differs from the code" for key, got, want in checks if got != want]
    if (model.endgame_below, model.opening_fullmoves, model.material_margin) != (
        gen.PHASE_ENDGAME_BELOW,
        gen.PHASE_OPENING_FULLMOVES,
        gen.MATERIAL_MARGIN,
    ) or model.danger_edges != gen.DANGER_EDGES:
        problems.append("level-2 observation thresholds differ from gnn_chess.aif.hierarchy")
    if model.W_plan.shape != (len(model.plans), len(FEATURE_NAMES)):
        problems.append("W_plan must be [plans, features]")
    commitment = float(spec.tensor("plan_commitment")[0])
    if not np.allclose(model.B_plan, gen.plan_transition(commitment)):
        problems.append("B_f1 is not the declared persistence transition")
    return problems


# --------------------------------------------------------------------------- M11


def bind_m11(spec: GNNSpec, **overrides: int) -> FullBoardParams:
    """Full-board parameters whose opponent types include theory-of-mind mirrors."""
    _family(spec, "M11")
    names = spec.binding_list("opponent_types")
    mirrors = set(spec.binding_list("mirror_types"))
    types = MirrorOpponentTypes(
        names,
        spec.tensor("beta_opp"),
        spec.tensor("W_opp"),
        mirror=tuple(name in mirrors for name in names),
        C_out=spec.tensor("C_m69"),
        eval_bins=spec.tensor("eval_bins"),
        C_eval=spec.tensor("C_m70"),
        k_eval=float(spec.tensor("k_eval")[0]),
        draw_band=float(spec.tensor("draw_band")[0]),
    )
    return bind_full_board_params(spec, types=types, overrides=dict(overrides))


@register("M11")
def conformance_m11(spec: GNNSpec) -> list[str]:
    problems = check_full_board(spec)
    params = bind_m11(spec)
    names = spec.binding_list("opponent_types")
    mirrors = spec.binding_list("mirror_types")
    if names != gen.M11_TYPES:
        problems.append("chess:opponent_types differs from the M11 type set in code")
    if not mirrors or any(m not in names for m in mirrors):
        problems.append("chess:mirror_types must name declared opponent types")
    for m in mirrors:
        if m in names and not np.array_equal(params.types.weights[names.index(m)], params.W_eval):
            problems.append(f"W_opp row {m} must equal W_eval (the agent's own evaluation)")
    if spec.binding("theory_of_mind_depth") != "1":
        problems.append("M11 declares theory-of-mind depth 1")
    return problems


# ------------------------------------------------------------------ factories


def meta_agent(policy: str = "efe") -> MetaReasoningAgent:
    """Shallow full-board agent plus the M7 query decision, both from packaged models."""
    from gnn_chess.models import load

    return MetaReasoningAgent(
        GNNChessAgent.from_model(),
        bind_m7(load("eval_uncertainty_m7")),
        policy=policy,
        name=f"gnn-meta-{policy}",
    )


def hierarchical_agent() -> HierarchicalAgent:
    from gnn_chess.models import load

    return HierarchicalAgent(GNNChessAgent.from_model(), bind_m8(load("hierarchical_m8")))


def tom_agent(name: str = "gnn-k1") -> GNNChessAgent:
    from gnn_chess.models import load

    spec = load("multiagent_m11")
    return GNNChessAgent(params=bind_m11(spec), spec_sha256=spec.sha256, name=name)
