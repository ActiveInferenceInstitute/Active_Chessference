"""M1: Gardner 5x5 minichess model (tier T-C, oracle transitions).

The structure mirrors the full-board model (M5+M6) on a 5x5 board: 25 square
factors with 13 values each, the side to move and a binned halfmove clock, the
opponent's type and the eventual outcome; observations of every square through
one tied likelihood ``A_sq``; the opponent's reply over the dynamic legal list;
outcome and evaluation-readout preferences. The rules are those of
``gnn_chess.variants.minichess`` (Mhalla and Prost 2013 rule set) and their
source digest is recorded in the binding.
"""

from __future__ import annotations

import hashlib
from importlib import resources

import numpy as np

from gnn_chess.complexity.references import MAX_LEGAL_MOVES
from gnn_chess.encode.square_factor import SQUARE_VALUES
from gnn_chess.gnn.emit import (
    board_states_declaration,
    document,
    legal_moves_declaration,
    parameter,
    policy_declaration,
)
from gnn_chess.variants import minichess as mc

VARIANT = mc.GARDNER
OPPONENT_TYPES: tuple[str, ...] = ("uniform", "materialist", "positional", "tactician")
BETA_OPP = np.array([0.0, 3.0, 3.0, 3.0])
W_OPP = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
    ]
)
W_EVAL = np.ones(len(mc.FEATURE_NAMES))
K_EVAL = 0.6
DRAW_BAND = 0.5
OUTCOMES: tuple[str, ...] = ("loss", "draw", "win")
C_OUTCOME = np.array([-8.0, 0.0, 8.0])
EVAL_BINS = np.linspace(-10.0, 10.0, 41)
C_EVAL = 0.3 * EVAL_BINS
GAMMA = 16.0
D_TYPE = np.full(len(OPPONENT_TYPES), 1.0 / len(OPPONENT_TYPES))
CLOCK_BINS = 11
PLANNER = {"horizon_plies": 2, "beam_width": 4, "reply_beam": 4, "candidate_limit": 0}
#: Self-computed perft of the Gardner start position (no published reference was
#: found; tests cross-check against an independent naive generator).
PERFT = (7, 53, 506, 4775)
SOURCES = ("variants/minichess.py", "oracle/board.py")


def rules_hash() -> str:
    """SHA-256 over the minichess engine and the board primitives it imports."""
    digest = hashlib.sha256()
    package = resources.files("gnn_chess")
    for name in SOURCES:
        digest.update(name.encode())
        digest.update(package.joinpath(name).read_bytes())
    return "sha256:" + digest.hexdigest()


def squares() -> tuple[str, ...]:
    return tuple(mc.square_name(VARIANT, sq) for sq in range(VARIANT.squares))


def emit() -> str:
    n = VARIANT.squares
    side, clock, opp, out, ev = n, n + 1, n + 2, n + 3, n + 4
    k, nf, sv = len(OPPONENT_TYPES), len(mc.FEATURE_NAMES), len(SQUARE_VALUES)
    annotation = f"""\
Gardner minichess model (family M1, representation tier T-C). Hidden factors
s_f0..s_f{n - 1} are the {n} squares of the 5x5 board (a1..e5), each with the
13 square values of the standard encoding; s_f{side} is the side to move and
s_f{clock} the halfmove clock in tens (fifty-move draw at bin 10); s_f{opp} is
the opponent's type ({", ".join(OPPONENT_TYPES)}) and s_f{out} the eventual
outcome from the agent's side. Rules (chess:rules_oracle): classical chess on
5x5 from the position rnbqk/ppppp/5/PPPPP/RNBQK, with no two-square pawn move,
no en passant and no castling (Mhalla and Prost 2013); promotion to queen, rook,
bishop or knight; stalemate, insufficient material, the fifty-move rule and
threefold repetition draw. B_board is the handle of that rules oracle. The
opponent reply o_m{opp} has a Boltzmann likelihood per type over the legal
replies; o_m{out} and the evaluation readout o_m{ev} carry the preferences, as
in the full-board model. All constants are declared assumptions, not fitted
values. Perft counts are self-computed (no published reference was found)."""
    board_states = sv**n * 2 * CLOCK_BINS
    lines = [
        legal_moves_declaration(),
        board_states_declaration(board_states),
        policy_declaration(MAX_LEGAL_MOVES),
    ]
    lines += [f"s_f{i}[{sv},1,type=int]   # square {name}" for i, name in enumerate(squares())]
    lines += [
        f"s_f{side}[2,1,type=int]   # side to move",
        f"s_f{clock}[{CLOCK_BINS},1,type=int]  # halfmove clock // 10",
        f"s_f{opp}[{k},1,type=int]   # opponent type",
        f"s_f{out}[{len(OUTCOMES)},1,type=int]   # eventual outcome {{loss, draw, win}}",
    ]
    lines += [f"o_m{i}[{sv},1,type=int]" for i in range(n)]
    lines += [
        f"o_m{side}[2,1,type=int]",
        f"o_m{clock}[{CLOCK_BINS},1,type=int]",
        f"o_m{opp}[num_legal_moves,1,type=int]   # opponent's reply (sorted-UCI legal list)",
        f"o_m{out}[{len(OUTCOMES)},1,type=int]",
        f"o_m{ev}[{len(EVAL_BINS)},1,type=int]   # evaluation readout bin",
        "u_c0[num_legal_moves,1,type=int]",
        f"A_sq[{sv},{sv},type=float]",
        f"A_m{side}[2,2,type=float]",
        f"A_m{clock}[{CLOCK_BINS},{CLOCK_BINS},type=float]",
        f"A_m{opp}[num_legal_moves,{k},type=float]   # oracle-derived Boltzmann reply likelihood",
        f"A_m{out}[{len(OUTCOMES)},{len(OUTCOMES)},type=float]",
        f"A_m{ev}[{len(EVAL_BINS)},num_board_states,type=float]",
        "B_board[num_legal_moves,type=float]   # TransitionOracle handle",
        f"B_f{opp}[{k},{k},1,type=float]",
        f"B_f{out}[{len(OUTCOMES)},{len(OUTCOMES)},1,type=float]",
        f"C_m{out}[{len(OUTCOMES)},type=float]",
        f"C_m{ev}[{len(EVAL_BINS)},type=float]",
        f"eval_bins[{len(EVAL_BINS)},type=float]",
        f"D_f{opp}[{k},type=float]",
        "E[num_legal_moves,type=float]",
        f"beta_opp[{k},type=float]",
        f"W_opp[{k},{nf},type=float]",
        f"W_eval[{nf},type=float]",
        "k_eval[1,type=float]",
        "draw_band[1,type=float]",
        "gamma[1,type=float]",
        "G[pi,type=float]",
        "t[1,type=int]",
    ]
    edges: list[str] = []
    for i in range(n):
        edges += [f"s_f{i}-A_sq", f"A_sq-o_m{i}"]
    for factor in (side, clock):
        edges += [f"s_f{factor}-A_m{factor}", f"A_m{factor}-o_m{factor}"]
    edges += [f"s_f{i}-B_board" for i in range(clock + 1)]
    edges.append("u_c0-B_board")
    edges += [f"B_board>s_f{i}" for i in range(clock + 1)]
    edges += [f"s_f{opp}-B_f{opp}", f"B_f{opp}>s_f{opp}", f"D_f{opp}-s_f{opp}"]
    edges += [f"s_f{i}-A_m{opp}" for i in range(clock + 1)]
    edges += [f"s_f{opp}-A_m{opp}", f"A_m{opp}-o_m{opp}", f"beta_opp>A_m{opp}", f"W_opp>A_m{opp}"]
    edges += [f"s_f{i}>s_f{out}" for i in range(clock + 1)]
    edges += [f"W_eval>s_f{out}", f"k_eval>s_f{out}", f"draw_band>s_f{out}"]
    edges += [
        f"s_f{out}-B_f{out}",
        f"B_f{out}>s_f{out}",
        f"s_f{out}-A_m{out}",
        f"A_m{out}-o_m{out}",
    ]
    edges += [f"s_f{i}-A_m{ev}" for i in range(clock + 1)]
    edges += [f"A_m{ev}-o_m{ev}", f"W_eval>A_m{ev}", f"eval_bins>A_m{ev}"]
    edges += [f"t-s_f{side}", "E>G", f"C_m{out}>G", f"C_m{ev}>G", "gamma>G", "G>u_c0"]
    params = [
        parameter("A_sq", np.eye(sv)),
        parameter(f"A_m{side}", np.eye(2)),
        parameter(f"A_m{clock}", np.eye(CLOCK_BINS)),
        parameter(f"A_m{out}", np.eye(len(OUTCOMES))),
        parameter(f"B_f{opp}", np.eye(k)[:, :, None]),
        parameter(f"B_f{out}", np.eye(len(OUTCOMES))[:, :, None]),
        parameter(f"C_m{out}", C_OUTCOME),
        parameter(f"C_m{ev}", C_EVAL),
        parameter("eval_bins", EVAL_BINS),
        parameter(f"D_f{opp}", D_TYPE),
        parameter("beta_opp", BETA_OPP),
        parameter("W_opp", W_OPP),
        parameter("W_eval", W_EVAL),
        parameter("k_eval", [K_EVAL]),
        parameter("draw_band", [DRAW_BAND]),
        parameter("gamma", [GAMMA]),
    ]
    equations = f"""\
s' = oracle(s, u)   (Gardner minichess rules; refuses illegal u)
P(o_m{opp} = r | s, k) = softmax_r(beta_opp[k] * sign(mover) * W_opp[k] . features(s . r))
q(k) <- q(k) P(o_m{opp} = r | s, k) / Z   after each opponent move
G(u) = E_Q[-ln sigma(C_m{out})] + E_Q[-ln sigma(C_m{ev})] - I(s_f{opp}; o_m{opp} | u) + E_r[sum_u' Q(u') G(u')]
Q(u) = sigma(ln E - gamma G(u)),  E uniform over oracle-legal moves"""
    ontology = [f"s_f{i}=HiddenState" for i in range(out + 1)]
    ontology += [f"o_m{i}=Observation" for i in range(ev + 1)]
    ontology += [
        "u_c0=Action",
        "A_sq=LikelihoodMatrix",
        *(f"A_m{i}=LikelihoodMatrix" for i in (side, clock, opp, out, ev)),
        "B_board=TransitionMatrix",
        f"B_f{opp}=TransitionMatrix",
        f"B_f{out}=TransitionMatrix",
        f"C_m{out}=LogPreferenceVector",
        f"C_m{ev}=LogPreferenceVector",
        f"D_f{opp}=Prior",
        "E=Habit",
        "beta_opp=Precision",
        "gamma=Precision",
        "pi=PolicyVector",
        "G=ExpectedFreeEnergy",
        "t=Time",
    ]
    model_parameters = [
        "b_tensor_order: next_state_previous_state_action",
        f"num_factors: {out + 1}",
        f"num_modalities: {ev + 1}",
        *(f"{key}: {value}" for key, value in PLANNER.items()),
        "candidate_generator: uniform_legal",
        "search: sophisticated_beam",
        "action_selection: map",
        "state_information_gain: excluded",
    ]
    binding = [
        "chess:family=M1",
        f"chess:variant={VARIANT.name}",
        f"chess:board={VARIANT.width}x{VARIANT.height}",
        f"chess:start_fen={VARIANT.start_fen}",
        "chess:rules_oracle=gnn_chess.variants.minichess",
        f"chess:rules_oracle_hash={rules_hash()}",
        "chess:rules=classical_without_double_push_en_passant_castling(Mhalla_Prost_2013)",
        "chess:promotions=q,r,b,n",
        "chess:tier=T-C",
        "chess:encoding=square_factor",
        f"chess:squares={','.join(squares())}",
        f"chess:square_values={','.join(SQUARE_VALUES)}",
        "chess:clock_encoding=halfmove_div_10_cap_10",
        "chess:history_policy=oracle_adjudicated",
        "chess:action_encoding=legal_list_sorted_uci",
        "chess:dynamic_dimensions=num_legal_moves",
        "chess:legality=hard_prior",
        "chess:transition=oracle(deterministic_rules,pure,illegal_action=refuse)",
        f"chess:perft={','.join(str(x) for x in PERFT)}",
        "chess:perft_provenance=self_computed",
        f"chess:features={','.join(mc.FEATURE_NAMES)}",
        f"chess:opponent_types={','.join(OPPONENT_TYPES)}",
        "chess:opponent_likelihood=boltzmann(beta_opp,W_opp)",
        "chess:outcome_model=logistic(W_eval,k_eval,draw_band)",
        "chess:eval_readout=linear_interpolation(eval_bins)",
        f"chess:outcomes={','.join(OUTCOMES)}",
        "chess:theory_of_mind_depth=0",
        "chess:focal_color=either",
    ]
    sections = [
        ("GNNSection", "GardnerMinichessPOMDP"),
        ("GNNVersionAndFlags", "GNN v1.1"),
        ("ModelName", "Gardner 5x5 minichess active inference agent"),
        ("ModelAnnotation", annotation),
        ("StateSpaceBlock", "\n".join(lines)),
        ("Connections", "\n".join(edges)),
        ("InitialParameterization", "\n".join(params)),
        ("Equations", equations),
        ("Time", "Dynamic\nDiscreteTime=t\nModelTimeHorizon=2"),
        ("ActInfOntologyAnnotation", "\n".join(ontology)),
        ("ModelParameters", "\n".join(model_parameters)),
        ("ChessBinding", "\n".join(binding)),
        ("Footer", "GardnerMinichessPOMDP"),
        ("Signature", "Generated by scripts/generate_models.py (gnn_chess.generate.minichess)"),
    ]
    return document("GNN model: Gardner 5x5 minichess with opponent-type inference", sections)
