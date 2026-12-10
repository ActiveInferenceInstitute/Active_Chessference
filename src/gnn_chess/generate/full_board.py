"""M5/M6: the full-board, opponent-modeling chess model (tier T-C, oracle transitions).

Hidden state is the square-factor encoding (64 squares x 13 values plus side to
move, castling rights, en passant file and a binned halfmove clock), the
opponent's type, and the game's eventual outcome from the agent's side. The
board is observed through one tied likelihood ``A_sq`` (identity: the board is
fully observed; a confusion matrix turns this into the perceptual model M10).

The joint transition over ~10^44.7 legal positions cannot be a dense tensor, so
``B_board`` is a declared handle for the rules oracle (``chess:transition``); the
oracle's source digest is recorded in the binding (GCH-ENC-002). The opponent's
move likelihood ``A_m68`` is computed over the dynamic legal-reply list from the
declared precisions ``beta_opp`` and feature weights ``W_opp``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from gnn_chess.complexity.references import MAX_LEGAL_MOVES
from gnn_chess.encode.features import FEATURE_NAMES
from gnn_chess.encode.square_factor import (
    CASTLING_SIZE,
    CLOCK_BINS,
    EP_VALUES,
    SIDE_VALUES,
    SQUARE_VALUES,
    SQUARES,
)
from gnn_chess.gnn.emit import (
    board_states_declaration,
    document,
    legal_moves_declaration,
    parameter,
    policy_declaration,
)
from gnn_chess.oracle.interface import oracle_hash
from gnn_chess.oracle.perft import REFERENCE_PERFT

OPPONENT_TYPES: tuple[str, ...] = ("uniform", "materialist", "positional", "tactician")
BETA_OPP = np.array([0.0, 3.0, 3.0, 3.0])
W_OPP = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    ]
)
W_EVAL = np.ones(len(FEATURE_NAMES))
K_EVAL = 0.6
DRAW_BAND = 0.5
OUTCOMES: tuple[str, ...] = ("loss", "draw", "win")
C_OUTCOME = np.array([-8.0, 0.0, 8.0])
# Readout bin centres in pawns, wide enough that no material balance clips them.
EVAL_BINS = np.linspace(-40.0, 40.0, 161)
LAMBDA_EVAL = 0.3
C_EVAL = LAMBDA_EVAL * EVAL_BINS
GAMMA = 16.0
D_TYPE = np.full(len(OPPONENT_TYPES), 1.0 / len(OPPONENT_TYPES))
PLANNER = {
    "horizon_plies": 2,
    "beam_width": 4,
    "reply_beam": 4,
    "candidate_limit": 0,
}

N_SQ = 64
SIDE, CASTLE, EP, CLOCK, OPP, OUT, EVAL = 64, 65, 66, 67, 68, 69, 70
AUX_LIKELIHOODS = (
    (SIDE, "A_m64", len(SIDE_VALUES)),
    (CASTLE, "A_m65", CASTLING_SIZE),
    (EP, "A_m66", len(EP_VALUES)),
    (CLOCK, "A_m67", CLOCK_BINS),
)


@dataclass(frozen=True)
class FullBoardVariant:
    """What an extension of the full-board document changes (M5+M6 is the default).

    Every field not listed here is shared, so extensions such as M11 reuse the
    square-factor declaration instead of copying it.
    """

    family: str = "M5+M6"
    section: str = "ChessFullBoardOpponentPOMDP"
    model_name: str = "Full-board chess active inference agent with opponent-type inference"
    title: str = "GNN model: full-board chess with opponent-type inference"
    generator: str = "gnn_chess.generate.full_board"
    types: tuple[str, ...] = OPPONENT_TYPES
    beta: NDArray[np.float64] = field(default_factory=lambda: BETA_OPP)
    w_opp: NDArray[np.float64] = field(default_factory=lambda: W_OPP)
    d_type: NDArray[np.float64] = field(default_factory=lambda: D_TYPE)
    opponent_likelihood: str = "boltzmann(beta_opp,W_opp)"
    theory_of_mind_depth: int = 0
    annotation_extra: str = ""
    equations_extra: tuple[str, ...] = ()
    model_parameters_extra: tuple[str, ...] = ()
    binding_extra: tuple[str, ...] = ()


def emit() -> str:
    """Emit the committed full-board GNN document."""
    return emit_variant(FullBoardVariant())


def emit_variant(v: FullBoardVariant) -> str:
    """Emit a document with the full-board structure for the given variant."""
    k = len(v.types)
    nf = len(FEATURE_NAMES)
    sv = len(SQUARE_VALUES)
    board_states = (
        sv ** len(SQUARES) * len(SIDE_VALUES) * CASTLING_SIZE * len(EP_VALUES) * CLOCK_BINS
    )
    annotation = f"""\
Full-board chess model (families M5 + M6, representation tier T-C). Hidden
factors s_f0..s_f63 are the 64 squares (a1..h8), each with 13 values (empty,
then white and black pawn, knight, bishop, rook, queen, king). s_f64..s_f67 are
the side to move, the castling-rights bitmask (K=1, Q=2, k=4, q=8), the en passant
file and the halfmove clock in tens (fifty-move rule at bin 10). s_f68 is the
opponent's type ({", ".join(v.types)}); s_f69 is the game's eventual
outcome from the agent's side (loss, draw, win).
Every square is observed through one tied likelihood A_sq. The identity matrix
declared here means the board is fully observed, so ambiguity is zero and the
model is a fully observed POMDP; replacing A_sq with a confusion matrix gives
the perceptual model (M10) without changing any other declaration.
The joint state space (about 10^44.7 legal positions; 13^64 raw) cannot carry a
dense B, so B_board is the handle of the rules oracle named in ChessBinding.
The opponent move o_m68 has a likelihood over the dynamic legal-reply list:
softmax(beta_opp[k] * W_opp[k] . features(reply)) for type k. Its information
gain about s_f68 is the epistemic term that values probing moves. At the
planning horizon the outcome prior is logistic in W_eval . features with slope
k_eval and draw band draw_band, and o_m70 is a binned readout of the same
evaluation with a linear log preference C_m70 (lambda 0.3 per pawn): the
layered preference of spec 9.1, which keeps won positions ordered after the
outcome forecast saturates. These are model assumptions, not fitted values.
G is the expected cost E_q(o)[-ln softmax(C)] over o_m69 and o_m70, minus the
information gain about s_f68, plus the expected continuation; the state
information gain about the next board (the reply's entropy) is reported but
excluded (ModelParameters state_information_gain), see docs/theory.md."""
    if v.annotation_extra:
        annotation += "\n" + v.annotation_extra
    lines: list[str] = [
        legal_moves_declaration(),
        board_states_declaration(board_states),
        policy_declaration(MAX_LEGAL_MOVES),
    ]
    for i, name in enumerate(SQUARES):
        lines.append(f"s_f{i}[{sv},1,type=int]   # square {name}")
    lines += [
        f"s_f{SIDE}[{len(SIDE_VALUES)},1,type=int]   # side to move {{white, black}}",
        f"s_f{CASTLE}[{CASTLING_SIZE},1,type=int]  # castling rights bitmask",
        f"s_f{EP}[{len(EP_VALUES)},1,type=int]   # en passant file {{none, a..h}}",
        f"s_f{CLOCK}[{CLOCK_BINS},1,type=int]  # halfmove clock // 10, capped at 10",
        f"s_f{OPP}[{k},1,type=int]   # opponent type",
        f"s_f{OUT}[{len(OUTCOMES)},1,type=int]   # eventual outcome {{loss, draw, win}}",
    ]
    for i, name in enumerate(SQUARES):
        lines.append(f"o_m{i}[{sv},1,type=int]   # observed square {name}")
    lines += [
        f"o_m{SIDE}[{len(SIDE_VALUES)},1,type=int]",
        f"o_m{CASTLE}[{CASTLING_SIZE},1,type=int]",
        f"o_m{EP}[{len(EP_VALUES)},1,type=int]",
        f"o_m{CLOCK}[{CLOCK_BINS},1,type=int]",
        f"o_m{OPP}[num_legal_moves,1,type=int]   # opponent's reply (sorted-UCI legal list)",
        f"o_m{OUT}[{len(OUTCOMES)},1,type=int]   # observed result at game end",
        f"o_m{EVAL}[{len(EVAL_BINS)},1,type=int]   # evaluation readout bin",
        "u_c0[num_legal_moves,1,type=int]   # agent move (sorted-UCI legal list)",
        f"A_sq[{sv},{sv},type=float]   # tied per-square likelihood",
    ]
    for _, name, size in AUX_LIKELIHOODS:
        lines.append(f"{name}[{size},{size},type=float]")
    lines += [
        f"A_m{OPP}[num_legal_moves,{k},type=float]   # oracle-derived Boltzmann reply likelihood",
        f"A_m{OUT}[{len(OUTCOMES)},{len(OUTCOMES)},type=float]",
        f"A_m{EVAL}[{len(EVAL_BINS)},num_board_states,type=float]   # oracle readout of W_eval . features",
        "B_board[num_legal_moves,type=float]   # TransitionOracle handle (no dense tensor)",
        f"B_f{OPP}[{k},{k},1,type=float]",
        f"B_f{OUT}[{len(OUTCOMES)},{len(OUTCOMES)},1,type=float]",
        f"C_m{OUT}[{len(OUTCOMES)},type=float]",
        f"C_m{EVAL}[{len(EVAL_BINS)},type=float]",
        f"eval_bins[{len(EVAL_BINS)},type=float]   # readout bin centres (pawns)",
        f"D_f{OPP}[{k},type=float]",
        "E[num_legal_moves,type=float]   # habit: uniform over legal moves (hard legality prior)",
        f"beta_opp[{k},type=float]",
        f"W_opp[{k},{nf},type=float]",
        f"W_eval[{nf},type=float]",
        "k_eval[1,type=float]",
        "draw_band[1,type=float]",
        "gamma[1,type=float]",
        "G[pi,type=float]",
        "t[1,type=int]",
    ]
    state_space = "\n".join(lines)

    edges: list[str] = []
    for i in range(N_SQ):
        edges += [f"s_f{i}-A_sq", f"A_sq-o_m{i}"]
    for factor, name, _ in AUX_LIKELIHOODS:
        edges += [f"s_f{factor}-{name}", f"{name}-o_m{factor}"]
    edges += [f"s_f{i}-B_board" for i in range(CLOCK + 1)]
    edges.append("u_c0-B_board")
    edges += [f"B_board>s_f{i}" for i in range(CLOCK + 1)]
    edges += [f"s_f{OPP}-B_f{OPP}", f"B_f{OPP}>s_f{OPP}", f"D_f{OPP}-s_f{OPP}"]
    edges += [f"s_f{i}-A_m{OPP}" for i in range(CLOCK + 1)]
    edges += [f"s_f{OPP}-A_m{OPP}", f"A_m{OPP}-o_m{OPP}", f"beta_opp>A_m{OPP}", f"W_opp>A_m{OPP}"]
    edges += [f"s_f{i}>s_f{OUT}" for i in range(CLOCK + 1)]
    edges += [f"W_eval>s_f{OUT}", f"k_eval>s_f{OUT}", f"draw_band>s_f{OUT}"]
    edges += [
        f"s_f{OUT}-B_f{OUT}",
        f"B_f{OUT}>s_f{OUT}",
        f"s_f{OUT}-A_m{OUT}",
        f"A_m{OUT}-o_m{OUT}",
    ]
    edges += [f"s_f{i}-A_m{EVAL}" for i in range(CLOCK + 1)]
    edges += [f"A_m{EVAL}-o_m{EVAL}", f"W_eval>A_m{EVAL}", f"eval_bins>A_m{EVAL}"]
    edges += ["t-s_f64", "E>G", f"C_m{OUT}>G", f"C_m{EVAL}>G", "gamma>G", "G>u_c0"]
    connections = "\n".join(edges)

    params = [
        parameter("A_sq", np.eye(sv)),
        *(parameter(name, np.eye(size)) for _, name, size in AUX_LIKELIHOODS),
        parameter(f"A_m{OUT}", np.eye(len(OUTCOMES))),
        parameter(f"B_f{OPP}", np.eye(k)[:, :, None]),
        parameter(f"B_f{OUT}", np.eye(len(OUTCOMES))[:, :, None]),
        parameter(f"C_m{OUT}", C_OUTCOME),
        parameter(f"C_m{EVAL}", C_EVAL),
        parameter("eval_bins", EVAL_BINS),
        parameter(f"D_f{OPP}", v.d_type),
        parameter("beta_opp", v.beta),
        parameter("W_opp", v.w_opp),
        parameter("W_eval", W_EVAL),
        parameter("k_eval", [K_EVAL]),
        parameter("draw_band", [DRAW_BAND]),
        parameter("gamma", [GAMMA]),
    ]
    equations = """\
s' = oracle(s, u)   (deterministic rules; refuses illegal u)
P(o_m68 = r | s, k) = softmax_r(beta_opp[k] * sign(mover) * W_opp[k] . features(s . r))
q(k) <- q(k) P(o_m68 = r | s, k) / Z   after each opponent move
P(s_f69 | s_H) = (sigma(-k_eval (e + draw_band)), 1 - win - loss, sigma(k_eval (e - draw_band))),  e = sign(agent) W_eval . features(s_H)
G(u) = E_Q[-ln sigma(C_m69)] + E_Q[-ln sigma(C_m70)] - I(s_f68; o_m68 | u) + E_r[sum_u' Q(u') G(u')]
Q(u) = sigma(ln E - gamma G(u)),  E uniform over oracle-legal moves"""
    if v.equations_extra:
        equations += "\n" + "\n".join(v.equations_extra)
    time = """\
Dynamic
DiscreteTime=t
ModelTimeHorizon=2"""
    ontology_lines = [f"s_f{i}=HiddenState" for i in range(OUT + 1)]
    ontology_lines += [f"o_m{i}=Observation" for i in range(EVAL + 1)]
    ontology_lines += [
        "u_c0=Action",
        "A_sq=LikelihoodMatrix",
        *(f"{name}=LikelihoodMatrix" for _, name, _ in AUX_LIKELIHOODS),
        f"A_m{OPP}=LikelihoodMatrix",
        f"A_m{OUT}=LikelihoodMatrix",
        f"A_m{EVAL}=LikelihoodMatrix",
        "B_board=TransitionMatrix",
        f"B_f{OPP}=TransitionMatrix",
        f"B_f{OUT}=TransitionMatrix",
        f"C_m{OUT}=LogPreferenceVector",
        f"C_m{EVAL}=LogPreferenceVector",
        f"D_f{OPP}=Prior",
        "E=Habit",
        "beta_opp=Precision",
        "gamma=Precision",
        "pi=PolicyVector",
        "G=ExpectedFreeEnergy",
        "t=Time",
    ]
    model_parameters = "\n".join(
        [
            "b_tensor_order: next_state_previous_state_action",
            f"num_factors: {OUT + 1}",
            f"num_modalities: {EVAL + 1}",
            *(f"{key}: {value}" for key, value in PLANNER.items()),
            "candidate_generator: uniform_legal",
            "search: sophisticated_beam",
            "action_selection: map",
            "state_information_gain: excluded",
            *v.model_parameters_extra,
        ]
    )
    initial_perft = REFERENCE_PERFT["initial"][1]
    binding = "\n".join(
        [
            f"chess:family={v.family}",
            "chess:variant=standard",
            "chess:rules_oracle=gnn_chess.oracle",
            f"chess:rules_oracle_hash={oracle_hash()}",
            "chess:tier=T-C",
            "chess:encoding=square_factor",
            f"chess:squares={','.join(SQUARES)}",
            f"chess:square_values={','.join(SQUARE_VALUES)}",
            "chess:castling_encoding=bitmask(K=1,Q=2,k=4,q=8)",
            f"chess:en_passant_values={','.join(EP_VALUES)}",
            "chess:clock_encoding=halfmove_div_10_cap_10",
            "chess:history_policy=oracle_adjudicated",
            "chess:action_encoding=legal_list_sorted_uci",
            "chess:dynamic_dimensions=num_legal_moves",
            "chess:legality=hard_prior",
            "chess:transition=oracle(deterministic_rules,pure,illegal_action=refuse)",
            f"chess:perft={','.join(str(n) for n in initial_perft)}",
            f"chess:features={','.join(FEATURE_NAMES)}",
            f"chess:opponent_types={','.join(v.types)}",
            f"chess:opponent_likelihood={v.opponent_likelihood}",
            "chess:outcome_model=logistic(W_eval,k_eval,draw_band)",
            "chess:eval_readout=linear_interpolation(eval_bins)",
            f"chess:outcomes={','.join(OUTCOMES)}",
            f"chess:theory_of_mind_depth={v.theory_of_mind_depth}",
            "chess:focal_color=either",
            *v.binding_extra,
        ]
    )
    sections = [
        ("GNNSection", v.section),
        ("GNNVersionAndFlags", "GNN v1.1"),
        ("ModelName", v.model_name),
        ("ModelAnnotation", annotation),
        ("StateSpaceBlock", state_space),
        ("Connections", connections),
        ("InitialParameterization", "\n".join(params)),
        ("Equations", equations),
        ("Time", time),
        ("ActInfOntologyAnnotation", "\n".join(ontology_lines)),
        ("ModelParameters", model_parameters),
        ("ChessBinding", binding),
        ("Footer", v.section),
        ("Signature", f"Generated by scripts/generate_models.py ({v.generator})"),
    ]
    return document(v.title, sections)
