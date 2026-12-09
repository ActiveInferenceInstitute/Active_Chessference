"""Cognition families: M7 metareasoning, M8 hierarchy, M11 theory of mind.

* M7 (``eval_uncertainty_m7``) is a small inline model (tier T-A) over the
  question "which shallow-ranked move is the reference-best move?". Its
  likelihoods are estimated from a recorded calibration run
  (``generate/data/m7_calibration.json``, produced by
  ``scripts/calibrate_m7.py``); the document records that file's SHA-256.
* M8 (``hierarchical_m8``) is the level-3 plan model above the full-board
  planner: a hidden strategic situation, a plan factor with a persistence
  transition, level-2 abstract observations and a plan-to-level-1 modulation
  matrix ``W_plan``. Its matrices are declared assumptions, not fitted values.
* M11 (``multiagent_m11``) is the full-board document with a fifth opponent
  type, ``mirror``: an EFE agent like this one (theory-of-mind depth 1).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gnn_chess.encode.features import FEATURE_NAMES
from gnn_chess.generate.full_board import (
    BETA_OPP,
    OPPONENT_TYPES,
    W_EVAL,
    W_OPP,
    FullBoardVariant,
    emit_variant,
)
from gnn_chess.gnn.emit import document, parameter, policy_declaration

FloatArray = NDArray[np.float64]
CALIBRATION_FILE = Path(__file__).resolve().parent / "data" / "m7_calibration.json"

# ---------------------------------------------------------------------------- M7

RANK_LABELS: tuple[str, ...] = ("rank1", "rank2", "rank3", "rank4plus")
QUERY_CONTROLS: tuple[str, ...] = ("none", "deep")
CORRECT_LABELS: tuple[str, ...] = ("wrong", "right")
COMPUTE_LABELS: tuple[str, ...] = ("cheap", "expensive")
C_CORRECT = np.array([0.0, 4.0])  # log-odds of playing the reference-best move
C_COMPUTE = np.array([0.0, -1.0])  # one nat for a deep query
M7_PLANNER = {
    "horizon_shallow": 2,
    "horizon_deep": 3,
    "deep_beam_width": 4,
    "deep_reply_beam": 4,
    "reference_horizon": 4,
    "reference_beam_width": 3,
    "reference_reply_beam": 3,
}


def rank_bin(rank: int) -> int:
    """Shallow rank (1-based) to a rank bin: 1, 2, 3, 4+."""
    if rank < 1:
        raise ValueError("ranks are 1-based")
    return min(rank, 4) - 1


def load_calibration(path: Path = CALIBRATION_FILE) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "gnn-chess-m7-calibration/v1":
        raise ValueError("unexpected M7 calibration schema")
    return data


def calibration_digest(path: Path = CALIBRATION_FILE) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def m7_tensors(calibration: dict[str, Any]) -> dict[str, FloatArray]:
    """Dirichlet(1)-smoothed estimates from the calibration records.

    Each record holds the shallow gap (nats between the best and second-best
    shallow G), the shallow rank of the deep search's choice and the shallow
    rank of the reference search's choice. The reference-best rank is the
    hidden state ``s``; the gap bin and the deep rank are its two readouts.
    """
    thresholds = np.asarray(calibration["gap_thresholds"], dtype=np.float64)
    gap_counts = np.ones((len(thresholds) + 1, len(RANK_LABELS)))
    deep_counts = np.ones((len(RANK_LABELS), len(RANK_LABELS)))
    prior_counts = np.ones(len(RANK_LABELS))
    for record in calibration["records"]:
        s = rank_bin(int(record["reference_rank"]))
        gap = int(np.searchsorted(thresholds, float(record["gap"]), side="right"))
        gap_counts[gap, s] += 1
        deep_counts[rank_bin(int(record["deep_rank"])), s] += 1
        prior_counts[s] += 1
    return {
        "A_m0": gap_counts / gap_counts.sum(axis=0, keepdims=True),
        "A_m1": deep_counts / deep_counts.sum(axis=0, keepdims=True),
        "D_f0": prior_counts / prior_counts.sum(),
        "gap_thresholds": thresholds,
    }


def emit_m7() -> str:
    calibration = load_calibration()
    tensors = m7_tensors(calibration)
    n_gap = len(tensors["gap_thresholds"]) + 1
    k = len(RANK_LABELS)
    annotation = f"""\
Metareasoning model (family M7, tier T-A) above the full-board agent. Hidden
s_f0 is the shallow rank (1, 2, 3, 4+) of the move a reference search prefers,
before deciding whether to search deeper. o_m0 is the shallow readout: the gap
in nats between the best and second-best shallow G, binned at gap_thresholds.
o_m1 is the deep readout: the shallow rank of the deep search's choice. o_m2
says whether the move finally played is the reference-best move and o_m3 says
whether compute was spent. The control u_c0 is whether to run the deep search
(horizon_deep) before moving. A_m0, A_m1 and D_f0 are Dirichlet(1)-smoothed
counts from {len(calibration["records"])} positions of the recorded calibration
run (chess:calibration_sha256; command in the calibration file). The deep
readout's correctness model assumes the deep choice is the reference-best move
exactly when its rank bin equals s (exact for ranks 1-3)."""
    state_space = f"""\
{policy_declaration(len(QUERY_CONTROLS))}
s_f0[{k},1,type=int]     # shallow rank of the reference-best move {{1,2,3,4+}}
o_m0[{n_gap},1,type=int]     # shallow G gap bin
o_m1[{k},1,type=int]     # shallow rank of the deep search's choice
o_m2[2,1,type=int]     # played move is the reference-best {{wrong, right}}
o_m3[2,1,type=int]     # compute spent {{cheap, expensive}}
u_c0[2,1,type=int]     # query {{none, deep}}
A_m0[{n_gap},{k},type=float]
A_m1[{k},{k},type=float]
B_f0[{k},{k},2,type=float]
C_m2[2,type=float]
C_m3[2,type=float]
D_f0[{k},type=float]
gap_thresholds[{n_gap - 1},type=float]
G[pi,type=float]
t[1,type=int]"""
    connections = """\
D_f0-s_f0
s_f0-A_m0
A_m0-o_m0
s_f0-A_m1
A_m1-o_m1
u_c0-A_m1
s_f0-B_f0
u_c0-B_f0
B_f0>s_f0
s_f0>o_m2
u_c0>o_m2
u_c0>o_m3
gap_thresholds>A_m0
C_m2>G
C_m3>G
G>u_c0
t-s_f0"""
    B = np.repeat(np.eye(k)[:, :, None], 2, axis=2)
    params = "\n".join(
        [
            parameter("A_m0", tensors["A_m0"]),
            parameter("A_m1", tensors["A_m1"]),
            parameter("B_f0", B),
            parameter("C_m2", C_CORRECT),
            parameter("C_m3", C_COMPUTE),
            parameter("D_f0", tensors["D_f0"]),
            parameter("gap_thresholds", tensors["gap_thresholds"]),
        ]
    )
    equations = """\
q(s) = sigma(ln D_f0 + ln A_m0[o_m0, :])
P(o_m2 = right | none) = q(s = rank1)
P(o_m2 = right | deep) = sum_s q(s) A_m1[s, s]
G(u) = E[-ln sigma(C_m2)] + E[-ln sigma(C_m3)] - [u = deep] I(s_f0 ; o_m1)
u* = argmin_u G(u); deep runs the full-board planner at horizon_deep"""
    model_parameters = "\n".join(
        ["b_tensor_order: next_state_previous_state_action"]
        + [f"{key}: {value}" for key, value in M7_PLANNER.items()]
    )
    binding = "\n".join(
        [
            "chess:family=M7",
            "chess:variant=standard",
            "chess:tier=T-A",
            "chess:object_model=full_board_m5",
            f"chess:states={','.join(RANK_LABELS)}",
            f"chess:controls={','.join(QUERY_CONTROLS)}",
            f"chess:correct_values={','.join(CORRECT_LABELS)}",
            f"chess:compute_values={','.join(COMPUTE_LABELS)}",
            "chess:readout_shallow=gap(G_second - G_first)",
            "chess:readout_deep=shallow_rank(deep_choice)",
            "chess:calibration=gnn_chess/generate/data/m7_calibration.json",
            f"chess:calibration_sha256={calibration_digest()}",
            "chess:estimation=dirichlet_counts(alpha=1)",
        ]
    )
    sections = [
        ("GNNSection", "ChessEvaluationUncertaintyM7"),
        ("GNNVersionAndFlags", "GNN v1.1"),
        ("ModelName", "Chess metareasoning: when to search deeper (evaluation uncertainty)"),
        ("ModelAnnotation", annotation),
        ("StateSpaceBlock", state_space),
        ("Connections", connections),
        ("InitialParameterization", params),
        ("Equations", equations),
        ("Time", "Dynamic\nDiscreteTime=t\nModelTimeHorizon=1"),
        (
            "ActInfOntologyAnnotation",
            "\n".join(
                [
                    "s_f0=HiddenState",
                    "o_m0=Observation",
                    "o_m1=Observation",
                    "o_m2=Observation",
                    "o_m3=Observation",
                    "u_c0=Action",
                    "A_m0=LikelihoodMatrix",
                    "A_m1=LikelihoodMatrix",
                    "B_f0=TransitionMatrix",
                    "C_m2=LogPreferenceVector",
                    "C_m3=LogPreferenceVector",
                    "D_f0=Prior",
                    "pi=PolicyVector",
                    "G=ExpectedFreeEnergy",
                    "t=Time",
                ]
            ),
        ),
        ("ModelParameters", model_parameters),
        ("ChessBinding", binding),
        ("Footer", "ChessEvaluationUncertaintyM7"),
        ("Signature", "Generated by scripts/generate_models.py (gnn_chess.generate.cognition)"),
    ]
    return document("GNN model: metareasoning over evaluation uncertainty (M7)", sections)


# ---------------------------------------------------------------------------- M8

SITUATIONS: tuple[str, ...] = ("initiative", "balanced", "winning", "pressure")
PLANS: tuple[str, ...] = ("attack", "consolidate", "convert", "defend")
PHASE_VALUES: tuple[str, ...] = ("opening", "middlegame", "endgame")
MATERIAL_VALUES: tuple[str, ...] = ("behind", "level", "ahead")
DANGER_VALUES: tuple[str, ...] = ("low", "medium", "high")

# Likelihoods: rows are observation bins, columns are situations.
A_PHASE = np.array(
    [
        [0.35, 0.40, 0.10, 0.30],
        [0.50, 0.40, 0.40, 0.50],
        [0.15, 0.20, 0.50, 0.20],
    ]
)
A_MATERIAL = np.array(
    [
        [0.15, 0.15, 0.05, 0.50],
        [0.60, 0.70, 0.20, 0.40],
        [0.25, 0.15, 0.75, 0.10],
    ]
)
A_DANGER = np.array(
    [
        [0.60, 0.50, 0.60, 0.15],
        [0.30, 0.35, 0.30, 0.35],
        [0.10, 0.15, 0.10, 0.50],
    ]
)
# Situation transitions over one plan window, B[next, previous, plan].
_B_BY_PLAN = {
    # attack pays from initiative, risks pressure from balanced, worsens pressure
    "attack": [
        [0.45, 0.30, 0.10, 0.10],
        [0.10, 0.45, 0.05, 0.15],
        [0.35, 0.05, 0.75, 0.00],
        [0.10, 0.20, 0.10, 0.75],
    ],
    # consolidate keeps a balanced position safe
    "consolidate": [
        [0.50, 0.15, 0.05, 0.05],
        [0.40, 0.80, 0.10, 0.40],
        [0.05, 0.02, 0.80, 0.00],
        [0.05, 0.03, 0.05, 0.55],
    ],
    # convert locks in a winning position and gains little elsewhere
    "convert": [
        [0.30, 0.05, 0.02, 0.05],
        [0.50, 0.85, 0.03, 0.15],
        [0.15, 0.03, 0.93, 0.00],
        [0.05, 0.07, 0.02, 0.80],
    ],
    # defend relieves pressure
    "defend": [
        [0.20, 0.05, 0.05, 0.10],
        [0.70, 0.90, 0.15, 0.60],
        [0.05, 0.02, 0.75, 0.00],
        [0.05, 0.03, 0.05, 0.30],
    ],
}
B_SITUATION = np.stack([np.array(_B_BY_PLAN[p]) for p in PLANS], axis=2)
C_PHASE = np.zeros(len(PHASE_VALUES))
C_MATERIAL = np.array([-2.0, 0.0, 2.0])
C_DANGER = np.array([0.0, -0.5, -2.0])
D_SITUATION = np.array([0.2, 0.6, 0.1, 0.1])
D_PLAN = np.full(len(PLANS), 1.0 / len(PLANS))
E_PLAN = np.full(len(PLANS), 1.0 / len(PLANS))
PLAN_COMMITMENT = 0.7  # probability the selected plan takes effect within one window
GAMMA_PLAN = 4.0
PLAN_UPDATE_PLIES = 4
# Plan -> level-1 modulation: per-plan W_eval rows over the full-board features.
W_PLAN = np.array(
    [
        [1.0, 1.0, 1.5, 1.5, 0.75, 1.5, 1.0],
        [1.0, 1.0, 0.75, 1.5, 1.5, 1.0, 1.0],
        [1.25, 0.75, 1.0, 1.0, 1.0, 1.0, 2.0],
        [1.0, 1.0, 0.75, 2.0, 1.25, 1.5, 0.5],
    ]
)
# Level-2 observation thresholds (documented in gnn_chess.aif.hierarchy).
PHASE_ENDGAME_BELOW = 0.35
PHASE_OPENING_FULLMOVES = 12
MATERIAL_MARGIN = 1.5
DANGER_EDGES = (2, 4)  # low < 2 <= medium < 4 <= high


def plan_transition(commitment: float = PLAN_COMMITMENT) -> FloatArray:
    """``B_plan[p', p, u] = c [p' = u] + (1 - c) [p' = p]``: the persistence transition."""
    k = len(PLANS)
    out = np.zeros((k, k, k))
    for u in range(k):
        for p in range(k):
            out[u, p, u] += commitment
            out[p, p, u] += 1.0 - commitment
    return out


def emit_m8() -> str:
    ns, npl = len(SITUATIONS), len(PLANS)
    nf = len(FEATURE_NAMES)
    annotation = f"""\
Hierarchical strategic/tactical model (family M8). Level 3: hidden s_f0 is the
strategic situation ({", ".join(SITUATIONS)}) and s_f1 is the plan in effect
({", ".join(PLANS)}); the control u_c1 selects a plan, which takes effect with
probability plan_commitment per window (the persistence transition B_f1). Level 2
supplies three deterministic abstract observations of the board from the agent's
side: game phase, material balance and own-king danger (gnn_chess.aif.hierarchy,
thresholds in ChessBinding). Level 1 is the full-board model full_board_m5: its
W_eval becomes the plan-belief-weighted row mixture q(s_f1) . W_plan, so the plan
sets the lower level's evaluation preferences top-down. The level-3 belief and
plan update every plan_update_plies agent moves, and immediately after a capture
or a check. A, B, C, D and W_plan are declared modelling assumptions, not fitted
values."""
    state_space = f"""\
{policy_declaration(npl)}
s_f0[{ns},1,type=int]     # strategic situation
s_f1[{npl},1,type=int]     # plan in effect
o_m0[{len(PHASE_VALUES)},1,type=int]     # phase bin
o_m1[{len(MATERIAL_VALUES)},1,type=int]     # material balance bin (agent side)
o_m2[{len(DANGER_VALUES)},1,type=int]     # own-king danger bin
u_c1[{npl},1,type=int]     # plan selection
A_m0[{len(PHASE_VALUES)},{ns},type=float]
A_m1[{len(MATERIAL_VALUES)},{ns},type=float]
A_m2[{len(DANGER_VALUES)},{ns},type=float]
B_f0[{ns},{ns},{npl},type=float]
B_f1[{npl},{npl},{npl},type=float]
C_m0[{len(PHASE_VALUES)},type=float]
C_m1[{len(MATERIAL_VALUES)},type=float]
C_m2[{len(DANGER_VALUES)},type=float]
D_f0[{ns},type=float]
D_f1[{npl},type=float]
E[{npl},type=float]
W_plan[{npl},{nf},type=float]
plan_commitment[1,type=float]
gamma_plan[1,type=float]
G[pi,type=float]
t[1,type=int]"""
    connections = """\
D_f0-s_f0
D_f1-s_f1
s_f0-A_m0
s_f0-A_m1
s_f0-A_m2
A_m0-o_m0
A_m1-o_m1
A_m2-o_m2
s_f0-B_f0
s_f1-B_f0
B_f0>s_f0
s_f1-B_f1
u_c1-B_f1
B_f1>s_f1
plan_commitment>B_f1
s_f1>W_plan
E>G
C_m0>G
C_m1>G
C_m2>G
gamma_plan>G
G>u_c1
t-s_f0"""
    params = "\n".join(
        [
            parameter("A_m0", A_PHASE),
            parameter("A_m1", A_MATERIAL),
            parameter("A_m2", A_DANGER),
            parameter("B_f0", B_SITUATION),
            parameter("B_f1", plan_transition()),
            parameter("C_m0", C_PHASE),
            parameter("C_m1", C_MATERIAL),
            parameter("C_m2", C_DANGER),
            parameter("D_f0", D_SITUATION),
            parameter("D_f1", D_PLAN),
            parameter("E", E_PLAN),
            parameter("W_plan", W_PLAN),
            parameter("plan_commitment", [PLAN_COMMITMENT]),
            parameter("gamma_plan", [GAMMA_PLAN]),
        ]
    )
    equations = """\
q(s_f1') = B_f1[:, :, u] q(s_f1)
q(s_f0') = sum_p q(s_f1' = p) B_f0[:, :, p] q(s_f0)
q(s_f0 | o) is proportional to q(s_f0') prod_m A_m[o_m, :]
G(u) = sum_m KL(A_m q(s_f0'|u) || sigma(C_m)) + E_q(s_f0'|u)[H(A_m)]
u* = argmax sigma(ln E - gamma_plan G(u));  level-1 W_eval = q(s_f1) . W_plan"""
    model_parameters = "\n".join(
        [
            "b_tensor_order: next_state_previous_state_action",
            "num_factors: 2",
            f"plan_update_plies: {PLAN_UPDATE_PLIES}",
            "plan_update_events: capture,check",
            "level1_model: full_board_m5",
        ]
    )
    binding = "\n".join(
        [
            "chess:family=M8",
            "chess:variant=standard",
            "chess:tier=T-A",
            "chess:object_model=full_board_m5",
            f"chess:situations={','.join(SITUATIONS)}",
            f"chess:plans={','.join(PLANS)}",
            f"chess:phase_values={','.join(PHASE_VALUES)}",
            f"chess:material_values={','.join(MATERIAL_VALUES)}",
            f"chess:danger_values={','.join(DANGER_VALUES)}",
            f"chess:features={','.join(FEATURE_NAMES)}",
            f"chess:phase_endgame_below={PHASE_ENDGAME_BELOW}",
            f"chess:phase_opening_fullmoves={PHASE_OPENING_FULLMOVES}",
            f"chess:material_margin={MATERIAL_MARGIN}",
            f"chess:danger_edges={','.join(str(e) for e in DANGER_EDGES)}",
        ]
    )
    ontology = [
        "s_f0=HiddenState",
        "s_f1=HiddenState",
        "o_m0=Observation",
        "o_m1=Observation",
        "o_m2=Observation",
        "u_c1=Action",
        "A_m0=LikelihoodMatrix",
        "A_m1=LikelihoodMatrix",
        "A_m2=LikelihoodMatrix",
        "B_f0=TransitionMatrix",
        "B_f1=TransitionMatrix",
        "C_m0=LogPreferenceVector",
        "C_m1=LogPreferenceVector",
        "C_m2=LogPreferenceVector",
        "D_f0=Prior",
        "D_f1=Prior",
        "E=Habit",
        "gamma_plan=Precision",
        "pi=PolicyVector",
        "G=ExpectedFreeEnergy",
        "t=Time",
    ]
    sections = [
        ("GNNSection", "ChessHierarchicalPlanM8"),
        ("GNNVersionAndFlags", "GNN v1.1"),
        ("ModelName", "Hierarchical chess model: strategic plans over the full-board planner"),
        ("ModelAnnotation", annotation),
        ("StateSpaceBlock", state_space),
        ("Connections", connections),
        ("InitialParameterization", params),
        ("Equations", equations),
        ("Time", "Dynamic\nDiscreteTime=t\nModelTimeHorizon=1"),
        ("ActInfOntologyAnnotation", "\n".join(ontology)),
        ("ModelParameters", model_parameters),
        ("ChessBinding", binding),
        ("Footer", "ChessHierarchicalPlanM8"),
        ("Signature", "Generated by scripts/generate_models.py (gnn_chess.generate.cognition)"),
    ]
    return document("GNN model: hierarchical strategic planning (M8)", sections)


# --------------------------------------------------------------------------- M11

MIRROR = "mirror"
BETA_MIRROR = 1.0  # per nat of the mirror agent's EFE
M11_TYPES: tuple[str, ...] = (*OPPONENT_TYPES, MIRROR)


def m11_variant() -> FullBoardVariant:
    k = len(M11_TYPES)
    return FullBoardVariant(
        family="M11",
        section="ChessMultiAgentToMPOMDP",
        model_name="Full-board chess agent with a theory-of-mind opponent type (depth 1)",
        title="GNN model: full-board chess with theory of mind (M11)",
        generator="gnn_chess.generate.cognition",
        types=M11_TYPES,
        beta=np.append(BETA_OPP, BETA_MIRROR),
        w_opp=np.vstack([W_OPP, W_EVAL]),
        d_type=np.full(k, 1.0 / k),
        opponent_likelihood="boltzmann(beta_opp,W_opp)+mirror(-beta_opp*G1)",
        theory_of_mind_depth=1,
        annotation_extra=(
            "M11 extension: the fifth opponent type, mirror, models the opponent as an\n"
            "active inference agent with this agent's own evaluation (its W_opp row equals\n"
            "W_eval) and outcome and readout preferences, planning one ply from the\n"
            "mover's side: P(r | s, mirror) = softmax_r(-beta_opp[mirror] * G1(s . r)).\n"
            "beta_opp[mirror] = 1 per nat; one pawn changes G1 by roughly 2.7 nats near\n"
            "equality, matching the precision of the other declared types (3 per pawn)."
        ),
        equations_extra=(
            "G1(s . r) = E[-ln sigma(C_m69)] + E[-ln sigma(C_m70)] from the mover's side, "
            "e = sign(mover) W_eval . features(s . r)",
        ),
        model_parameters_extra=("mirror_horizon_plies: 1",),
        binding_extra=(f"chess:mirror_types={MIRROR}",),
    )


def emit_m11() -> str:
    return emit_variant(m11_variant())
