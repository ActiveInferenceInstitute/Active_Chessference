"""M12: learning-from-games model (Dirichlet habits, maximum-likelihood precisions).

The document declares what is learned and from what: the opponent-type
likelihood of the full-board model (M6), whose precisions ``beta`` are refitted
from game records starting at ``beta_prior`` within ``beta_bounds``, and a
habit ``E`` over opening moves with a symmetric Dirichlet prior ``e_alpha``.
The feature weights ``W_opp`` are copied from the full-board model and the
conformance check requires them to stay identical.
"""

from __future__ import annotations

import numpy as np

from gnn_chess.complexity.references import MAX_LEGAL_MOVES
from gnn_chess.encode.features import FEATURE_NAMES
from gnn_chess.generate import full_board
from gnn_chess.gnn.emit import document, legal_moves_declaration, parameter, policy_declaration

E_ALPHA = 1.0
BETA_BOUNDS = (0.0, 20.0)
OPENING_PLIES = 8
BOOTSTRAP_SAMPLES = 200
CALIBRATION_BINS = 10


def emit() -> str:
    names = full_board.OPPONENT_TYPES
    k, nf = len(names), len(FEATURE_NAMES)
    annotation = f"""\
Learning-from-games model (family M12). It declares what the learning code
estimates and the priors it starts from; the estimates themselves are data
products written by `gnn-chess learn`, not tensors of this file (the
structure-only pattern of the GNN downstream-adoption guide).
s_f0 is the opponent's type ({", ".join(names)}) with prior D_f0. The opponent's
move o_m0 has the Boltzmann likelihood A_m0 = softmax(beta[k] * W_opp[k] . u)
over the legal moves, as in the full-board model. beta is re-estimated per type
by maximum likelihood within beta_bounds, starting from beta_prior (the
full-board beta_opp), with a game-level bootstrap interval. The habit E over
opening moves (first {OPENING_PLIES} plies) has a symmetric Dirichlet prior with
concentration e_alpha; its posterior mean is (e_alpha + n_a) / (K e_alpha + N).
Calibration of the type posterior is reported as top-label expected calibration
error, Brier score and log loss over {CALIBRATION_BINS} bins. No game database
is shipped: corpora are user-supplied PGN."""
    state_space = f"""\
{legal_moves_declaration()}
{policy_declaration(MAX_LEGAL_MOVES)}
s_f0[{k},1,type=int]   # opponent type
o_m0[num_legal_moves,1,type=int]   # observed move (sorted-UCI legal list)
u_c0[num_legal_moves,1,type=int]   # agent move in an opening position
A_m0[num_legal_moves,{k},type=float]   # Boltzmann likelihood with learned beta
D_f0[{k},type=float]
E[num_legal_moves,type=float]   # learned opening habit (Dirichlet posterior mean)
e_alpha[1,type=float]   # symmetric Dirichlet concentration of the habit prior
beta_prior[{k},type=float]   # starting precisions (full-board beta_opp)
beta_bounds[2,type=float]   # search interval for the precision estimates
W_opp[{k},{nf},type=float]   # feature weights per type (fixed, from full-board model)
G[pi,type=float]
t[1,type=int]"""
    connections = """\
D_f0-s_f0
s_f0-A_m0
A_m0-o_m0
beta_prior>A_m0
beta_bounds>A_m0
W_opp>A_m0
e_alpha>E
E>G
G>u_c0
t-s_f0"""
    params = "\n".join(
        [
            parameter("D_f0", np.full(k, 1.0 / k)),
            parameter("e_alpha", [E_ALPHA]),
            parameter("beta_prior", full_board.BETA_OPP),
            parameter("beta_bounds", list(BETA_BOUNDS)),
            parameter("W_opp", full_board.W_OPP),
        ]
    )
    equations = """\
log L_k(beta) = sum_t [ beta v_t(a_t) - log sum_a exp(beta v_t(a)) ],  v_t(a) = W_opp[k] . u_t(a)
beta_k = argmax_{beta in beta_bounds} log L_k(beta)   (concave; bisection on the score)
E(a | position) = (e_alpha + n_a) / (K e_alpha + N)
ECE = sum_b (n_b / n) |confidence_b - accuracy_b|"""
    ontology = """\
s_f0=HiddenState
o_m0=Observation
u_c0=Action
A_m0=LikelihoodMatrix
D_f0=Prior
E=Habit
e_alpha=DirichletConcentration
beta_prior=Precision
pi=PolicyVector
G=ExpectedFreeEnergy
t=Time"""
    model_parameters = f"""\
learning: maximum_likelihood_beta,dirichlet_habit
opening_plies: {OPENING_PLIES}
bootstrap_samples: {BOOTSTRAP_SAMPLES}
bootstrap_unit: game
calibration_bins: {CALIBRATION_BINS}"""
    binding = "\n".join(
        [
            "chess:family=M12",
            "chess:variant=standard",
            "chess:tier=T-A",
            "chess:learns_for=full_board_m5",
            f"chess:opponent_types={','.join(names)}",
            f"chess:features={','.join(FEATURE_NAMES)}",
            "chess:beta_estimator=mle_legal_softmax(bisection)",
            "chess:beta_interval=game_cluster_bootstrap_percentile_95",
            "chess:habit_estimator=dirichlet_posterior_mean(position_key=fen_first_four_fields)",
            "chess:calibration=ece_top_label,brier,log_loss",
            "chess:data=user_supplied_pgn",
        ]
    )
    sections = [
        ("GNNSection", "ChessLearningFromGames"),
        ("GNNVersionAndFlags", "GNN v1.1"),
        ("ModelName", "Learning opponent precisions and opening habits from games"),
        ("ModelAnnotation", annotation),
        ("StateSpaceBlock", state_space),
        ("Connections", connections),
        ("InitialParameterization", params),
        ("Equations", equations),
        ("Time", "Dynamic\nDiscreteTime=t\nModelTimeHorizon=1"),
        ("ActInfOntologyAnnotation", ontology),
        ("ModelParameters", model_parameters),
        ("ChessBinding", binding),
        ("Footer", "ChessLearningFromGames"),
        ("Signature", "Generated by scripts/generate_models.py (gnn_chess.generate.learning)"),
    ]
    return document("GNN model: learning opponent precisions and opening habits", sections)
