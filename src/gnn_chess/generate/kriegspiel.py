"""M9: blind KRK Kriegspiel — an exact-belief POMDP over the hidden Black king (tier T-C).

White sees its own king and rook; the Black king's square ``s_f0`` is hidden.
White's controls are move *attempts*; the referee's response ``o_m0`` is a
deterministic, oracle-derived function of the hidden square, so its
likelihood ``A_m0`` is computed, not tabulated. Black's move is predicted
with the declared defender model (``p_capture``). The belief over the 64
squares is exact. Preferences are inline: responses, the post-move
announcement, and two layered confinement readouts.
"""

from __future__ import annotations

import hashlib
from importlib import resources

import numpy as np

from gnn_chess.gnn.emit import declaration, document, parameter, policy_declaration
from gnn_chess.kriegspiel.rules import ANNOUNCEMENT_NAMES, RESPONSE_NAMES
from gnn_chess.oracle.interface import oracle_hash

C_RESPONSE = np.array([-0.3, 0.0, 0.0, 0.0, 8.0, -8.0])  # illegal .. stalemate
C_ANNOUNCEMENT = np.array([0.0, -8.0])  # silent, rook captured
LAMBDA_AREA = 0.08
MU_DISTANCE = 0.8
C_AREA = -LAMBDA_AREA * np.arange(65.0)
C_DISTANCE = -MU_DISTANCE * np.arange(8.0)
P_CAPTURE = 0.9
MAX_ATTEMPTS = 64
KRIEGSPIEL_SOURCES = ("rules.py", "belief.py", "agent.py")


def kriegspiel_hash() -> str:
    """SHA-256 over the referee, belief and agent sources (drift guard)."""
    digest = hashlib.sha256()
    package = resources.files("gnn_chess.kriegspiel")
    for name in KRIEGSPIEL_SOURCES:
        digest.update(name.encode())
        digest.update(package.joinpath(name).read_bytes())
    return "sha256:" + digest.hexdigest()


def emit() -> str:
    annotation = """\
Blind KRK Kriegspiel (family M9, tier T-C with an exact belief). White has a
king and a rook and cannot see the Black king. s_f0 is the Black king's square
(hidden); s_f1 and s_f2 are White's king and rook squares (observed exactly;
rook value 64 means captured). Controls u_c0 are move attempts on White's own
view of the board, sorted by UCI. The referee answers each attempt with o_m0:
illegal (White tries again), silent, check along a rank or a file, checkmate or
stalemate. After Black's move it announces only a rook capture (o_m1). A_m0 and
A_m1 are deterministic functions of the hidden square computed by the
oracle-checked KRK rules, so the posterior over the 64 squares is exact and the
epistemic value of an attempt is the entropy of its predicted response. Black's
move B_f0 follows the declared defender model: capture the rook with
probability p_capture when it can (always if that is its only move), otherwise
move uniformly; every legal move keeps support, so the true square never loses
mass. o_m4 (area of the rook-bounded box holding the king) and o_m5 (distance
between the kings) are layered confinement readouts with linear log
preferences. The constants lambda_area 0.08 and mu_distance 0.8 were chosen by
hand from a 3x3 grid on 20 pilot positions (seeds 1000-1019), disjoint from the
experiment seeds. They are declared assumptions, not fitted values."""
    state_space = f"""\
{declaration("num_attempts", MAX_ATTEMPTS, "int", "attempts per turn: declared maximum")}
{policy_declaration(MAX_ATTEMPTS)}
s_f0[64,1,type=int]   # Black king square (hidden)
s_f1[64,1,type=int]   # White king square (observed)
s_f2[65,1,type=int]   # rook square, 64 = captured (observed)
o_m0[6,1,type=int]   # referee response to an attempt
o_m1[2,1,type=int]   # announcement after Black's move
o_m2[64,1,type=int]   # observed White king square
o_m3[65,1,type=int]   # observed rook square
o_m4[65,1,type=int]   # confinement readout: box area 0..64
o_m5[8,1,type=int]   # readout: Chebyshev distance between the kings
u_c0[num_attempts,1,type=int]   # attempt on White's own view (sorted UCI)
A_m0[6,64,num_attempts,type=float]   # oracle-derived, deterministic in s_f0
A_m1[2,64,type=float]   # oracle-derived through the defender model
A_m2[64,64,type=float]
A_m3[65,65,type=float]
A_m4[65,64,type=float]   # oracle readout given s_f1, s_f2
A_m5[8,64,type=float]   # oracle readout given s_f1
B_f0[64,64,type=float]   # defender transition, oracle-derived given s_f1, s_f2
B_white[num_attempts,type=float]   # TransitionOracle handle for White's own pieces
C_m0[6,type=float]
C_m1[2,type=float]
C_m4[65,type=float]
C_m5[8,type=float]
D_f0[64,type=float]   # uniform over squares where the Black king can stand
p_capture[1,type=float]
G[pi,type=float]
t[1,type=int]"""
    connections = """\
D_f0-s_f0
s_f0-A_m0
s_f1-A_m0
s_f2-A_m0
u_c0-A_m0
A_m0-o_m0
s_f0-A_m1
s_f1-A_m1
s_f2-A_m1
p_capture>A_m1
A_m1-o_m1
s_f1-A_m2
A_m2-o_m2
s_f2-A_m3
A_m3-o_m3
s_f0-A_m4
s_f1-A_m4
s_f2-A_m4
A_m4-o_m4
s_f0-A_m5
s_f1-A_m5
A_m5-o_m5
s_f0-B_f0
s_f1-B_f0
s_f2-B_f0
p_capture>B_f0
B_f0>s_f0
s_f1-B_white
s_f2-B_white
u_c0-B_white
B_white>s_f1
B_white>s_f2
t-s_f0
C_m0>G
C_m1>G
C_m4>G
C_m5>G
G>u_c0"""
    params = "\n".join(
        [
            parameter("A_m2", np.eye(64)),
            parameter("A_m3", np.eye(65)),
            parameter("C_m0", C_RESPONSE),
            parameter("C_m1", C_ANNOUNCEMENT),
            parameter("C_m4", C_AREA),
            parameter("C_m5", C_DISTANCE),
            parameter("p_capture", [P_CAPTURE]),
        ]
    )
    equations = """\
r = referee(u, s_f0, s_f1, s_f2)   (deterministic; KRK rules checked against the oracle)
q(s_f0) <- q(s_f0) [referee(u, s_f0) = r] / Z   (exact correction)
q'(s') = sum_s q(s) B_f0(s' | s), conditioned on the o_m1 announcement   (exact prediction)
G(u) = sum_r q(r | u) E[-ln sigma(C) | r, u] - H(q(r | u))   (I(s_f0; o_m0 | u) = H(q(r | u)))
u* = argmin_u G(u) over attempts not tried this turn and not known to be illegal"""
    time = """\
Dynamic
DiscreteTime=t
ModelTimeHorizon=1"""
    ontology = """\
s_f0=HiddenState
s_f1=HiddenState
s_f2=HiddenState
o_m0=Observation
o_m1=Observation
o_m2=Observation
o_m3=Observation
o_m4=Observation
o_m5=Observation
u_c0=Action
A_m0=LikelihoodMatrix
A_m1=LikelihoodMatrix
A_m2=LikelihoodMatrix
A_m3=LikelihoodMatrix
A_m4=LikelihoodMatrix
A_m5=LikelihoodMatrix
B_f0=TransitionMatrix
B_white=TransitionMatrix
C_m0=LogPreferenceVector
C_m1=LogPreferenceVector
C_m4=LogPreferenceVector
C_m5=LogPreferenceVector
D_f0=Prior
pi=PolicyVector
G=ExpectedFreeEnergy
t=Time"""
    model_parameters = f"""\
b_tensor_order: next_state_previous_state_action
num_factors: 3
num_modalities: 6
horizon: 1
max_attempts_per_turn: {MAX_ATTEMPTS}
epistemic_term: state_information_gain_s_f0
lambda_area: {LAMBDA_AREA}
mu_distance: {MU_DISTANCE}"""
    binding = "\n".join(
        [
            "chess:family=M9",
            "chess:variant=kriegspiel_krk",
            "chess:rules_oracle=gnn_chess.oracle",
            f"chess:rules_oracle_hash={oracle_hash()}",
            "chess:referee=gnn_chess.kriegspiel.rules",
            f"chess:kriegspiel_hash={kriegspiel_hash()}",
            "chess:tier=T-C",
            "chess:belief=exact(s_f0,64)",
            "chess:focal_color=white",
            "chess:material=KR_vs_K",
            f"chess:responses={','.join(RESPONSE_NAMES)}",
            f"chess:announcements={','.join(ANNOUNCEMENT_NAMES)}",
            "chess:referee_rules=attempt_until_legal,announce_check_direction,"
            "announce_mate_and_stalemate,announce_rook_capture,black_attempts_not_modelled",
            "chess:defender_model=capture_preferring(p_capture)",
            "chess:action_encoding=attempts_on_own_view_sorted_uci",
            "chess:confinement=box_area(rook_lines),king_distance(chebyshev)",
        ]
    )
    sections = [
        ("GNNSection", "KriegspielKRK"),
        ("GNNVersionAndFlags", "GNN v1.1"),
        ("ModelName", "Blind KRK Kriegspiel agent with an exact belief over the hidden king"),
        ("ModelAnnotation", annotation),
        ("StateSpaceBlock", state_space),
        ("Connections", connections),
        ("InitialParameterization", params),
        ("Equations", equations),
        ("Time", time),
        ("ActInfOntologyAnnotation", ontology),
        ("ModelParameters", model_parameters),
        ("ChessBinding", binding),
        ("Footer", "KriegspielKRK"),
        ("Signature", "Generated by scripts/generate_models.py (gnn_chess.generate.kriegspiel)"),
    ]
    return document("GNN model: blind KRK Kriegspiel", sections)
