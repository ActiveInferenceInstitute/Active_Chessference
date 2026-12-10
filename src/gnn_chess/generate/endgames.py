"""M2 (KPK), M3 (KRK), M4 (KQK): exact endgame models (tiers T-B tablebase + T-C rules).

The document is a structural declaration: the hidden state is the canonical
White-to-move position (the order of the tablebase sidecar), the outcome
modality carries per-step preferences so faster mates cost less, and the
transition tensor is derived from the specialised rules generator composed with
the declared defender policy. The tablebase itself (exact WDL and DTM) is a
digest-pinned sidecar. Emission reads the committed sidecar and never re-solves
the endgame, so the drift guard stays fast; ``python -m gnn_chess.endgames.build
--check`` (a slow test) re-solves and compares bytes.
"""

from __future__ import annotations

import numpy as np

from gnn_chess.endgames.solve import SYMMETRY_NAMES
from gnn_chess.endgames.tablebase import (
    MODELS,
    SCHEMA,
    endgames_hash,
    horizon,
    packaged_digest,
    read_sidecar,
    sidecar_name,
    statistics,
)
from gnn_chess.gnn.emit import document, parameter, policy_declaration
from gnn_chess.oracle.interface import oracle_hash

C_OUTCOME = np.array([0.0, 8.0, -8.0, -16.0])  # ongoing, win, draw, forfeit
GAMMA = 16.0
MATERIAL_NAMES = {"KPK": "KPvK", "KRK": "KRvK", "KQK": "KQvK"}
PIECE_NAMES = {"KPK": "pawn", "KRK": "rook", "KQK": "queen"}


def emit(material: str) -> str:
    family = MODELS[material][1]
    digest = packaged_digest(material)
    stats = statistics(read_sidecar(material, digest))
    n = stats["white_nonterminal"] + 3
    k = stats["max_white_moves"]
    steps = horizon(stats)
    piece = PIECE_NAMES[material]
    promotion = ""
    if material == "KPK":
        promotion = (
            " A pawn promotion ends this model's episode: promotion to a queen or rook is"
            " absorbed as WIN or DRAW by the KQK (M4) or KRK (M3) tablebase entry of the"
            " resulting position, which is the bootstrap value of SPEC 12.5; bishop and"
            " knight promotions are draws (insufficient material). In play, the M4 or M3"
            " agent takes over after promotion."
        )
    annotation = f"""\
Exact king-and-{piece} versus king model (family {family}, tiers T-B and T-C). White,
the stronger side, is the agent. Hidden state s_f0 indexes the {n - 3} canonical
White-to-move positions that have a legal move, in the order of the tablebase
sidecar (raw index ((stm*64+wk)*64+bk)*64+x, canonical = minimum raw index over
the {SYMMETRY_NAMES[material]} symmetry orbit), then the absorbing outcomes WIN, DRAW
and FORFEIT. The board is observed exactly. Control u_c0 is a slot in the sorted-UCI
legal-move list of the canonical position; a slot beyond the list leads to FORFEIT
and the runtime legality mask is a hard prior. B_f0 is derived from the specialised
rules generator composed with the declared defender policy (the tablebase-optimal
defender maximises distance to mate and prefers any draw). Every step costs the
expected negative log preference of the outcome observation, and absorbing
outcomes keep accruing it, so a sooner mate is cheaper: with an optimal defender
model and high precision the policy is distance-to-mate optimal.{promotion}
The sidecar holds the exact tablebase (WDL from White's side; DTM in plies,
mate = 0, White-to-move win = 2n-1 for mate in n; fifty-move rule ignored)."""
    state_space = f"""\
{policy_declaration(k)}
s_f0[{n},1,type=int]   # canonical White-to-move position, or WIN/DRAW/FORFEIT
o_m0[{n},1,type=int]   # observed position (exact)
o_m1[4,1,type=int]   # outcome {{ongoing, win, draw, forfeit}}
u_c0[{k},1,type=int]   # legal-move slot (sorted UCI, canonical frame)
A_m0[{n},{n},type=float]   # identity (derived)
A_m1[4,{n},type=float]   # outcome of each state (derived)
B_f0[{n},{n},{k},type=float]   # rules generator + defender policy (derived, T-C)
C_m1[4,type=float]
D_f0[{n},type=float]   # uniform over the non-absorbing states (derived)
E[{k},type=float]
gamma[1,type=float]
G[pi,type=float]
t[1,type=int]"""
    connections = """\
D_f0-s_f0
s_f0-A_m0
s_f0-A_m1
A_m0-o_m0
A_m1-o_m1
s_f0-B_f0
u_c0-B_f0
B_f0>s_f0
t-s_f0
E>G
C_m1>G
gamma>G
G>u_c0"""
    params = "\n".join(
        [
            parameter("C_m1", C_OUTCOME),
            parameter("E", np.full(k, 1.0 / k)),
            parameter("gamma", [GAMMA]),
        ]
    )
    equations = """\
s' ~ B(s, u) = rules(s, u) composed with the defender policy, then canonicalised
G_tau(u|s) = E_{s'}[-ln sigma(C_m1)[o(s')] + V_{tau+1}(s')]
V_tau(s) = sum_u Q_tau(u|s) G_tau(u|s),  absorbing outcomes keep their cost
Q_tau(u|s) = sigma(ln E - gamma G_tau(u|s)) over the legal moves of s"""
    time = f"""\
Dynamic
DiscreteTime=t
ModelTimeHorizon={steps}"""
    ontology = """\
s_f0=HiddenState
o_m0=Observation
o_m1=Observation
u_c0=Action
A_m0=LikelihoodMatrix
A_m1=LikelihoodMatrix
B_f0=TransitionMatrix
C_m1=LogPreferenceVector
D_f0=Prior
E=Habit
gamma=Precision
pi=PolicyVector
G=ExpectedFreeEnergy
t=Time"""
    model_parameters = f"""\
b_tensor_order: next_state_previous_state_action
num_hidden_states: {n}
num_actions: {k}
num_timesteps: {steps}
state_information_gain: excluded
defender_policy: tablebase_optimal"""
    binding = [
        f"chess:family={family}",
        "chess:variant=standard",
        f"chess:material={MATERIAL_NAMES[material]}",
        "chess:rules_oracle=gnn_chess.endgames",
        f"chess:rules_oracle_hash={endgames_hash()}",
        f"chess:reference_oracle_hash={oracle_hash()}",
        "chess:tier=T-B+T-C",
        "chess:encoding=piece_centric",
        "chess:raw_index=((stm*64+wk)*64+bk)*64+x",
        f"chess:symmetry={SYMMETRY_NAMES[material]}",
        "chess:canonical=min_raw_index_over_orbit",
        "chess:states=sidecar_white_to_move_nonterminal,WIN,DRAW,FORFEIT",
        "chess:outcomes=ongoing,win,draw,forfeit",
        "chess:action_encoding=legal_list_sorted_uci_canonical_frame",
        "chess:legality=hard_prior",
        "chess:illegal_action=forfeit",
        "chess:history_policy=ignored(dtm_tablebase,no_fifty_move_rule)",
        "chess:defender_policy=tablebase_optimal",
        "chess:wdl_convention=white_side",
        "chess:dtm_units=plies",
        "chess:dtm_convention=mate_is_0,white_win_in_n_moves_is_2n-1",
        f"chess:sidecar={sidecar_name(material)}",
        f"chess:sidecar_sha256={digest}",
        f"chess:sidecar_schema={SCHEMA}",
        *(f"chess:{key}={value}" for key, value in stats.items()),
    ]
    if material == "KPK":
        binding += [
            "chess:promotion=queen:endgame_kqk_m4,rook:endgame_krk_m3,bishop:draw,knight:draw",
            "chess:externals=endgame_kqk_m4,endgame_krk_m3",
        ]
    title = f"GNN model: {MATERIAL_NAMES[material]} exact endgame agent ({family})"
    sections = [
        ("GNNSection", f"Endgame{material}{family}"),
        ("GNNVersionAndFlags", "GNN v1.1"),
        ("ModelName", f"{MATERIAL_NAMES[material]} exact endgame active inference agent"),
        ("ModelAnnotation", annotation),
        ("StateSpaceBlock", state_space),
        ("Connections", connections),
        ("InitialParameterization", params),
        ("Equations", equations),
        ("Time", time),
        ("ActInfOntologyAnnotation", ontology),
        ("ModelParameters", model_parameters),
        ("ChessBinding", "\n".join(binding)),
        ("Footer", f"Endgame{material}{family}"),
        ("Signature", "Generated by scripts/generate_models.py (gnn_chess.generate.endgames)"),
    ]
    return document(title, sections)
