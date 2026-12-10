# GNN model: KQvK exact endgame agent (M4)

## GNNSection
EndgameKQKM4

## GNNVersionAndFlags
GNN v1.1

## ModelName
KQvK exact endgame active inference agent

## ModelAnnotation
Exact king-and-queen versus king model (family M4, tiers T-B and T-C). White,
the stronger side, is the agent. Hidden state s_f0 indexes the 18081 canonical
White-to-move positions that have a legal move, in the order of the tablebase
sidecar (raw index ((stm*64+wk)*64+bk)*64+x, canonical = minimum raw index over
the dihedral8 symmetry orbit), then the absorbing outcomes WIN, DRAW
and FORFEIT. The board is observed exactly. Control u_c0 is a slot in the sorted-UCI
legal-move list of the canonical position; a slot beyond the list leads to FORFEIT
and the runtime legality mask is a hard prior. B_f0 is derived from the specialised
rules generator composed with the declared defender policy (the tablebase-optimal
defender maximises distance to mate and prefers any draw). Every step costs the
expected negative log preference of the outcome observation, and absorbing
outcomes keep accruing it, so a sooner mate is cheaper: with an optimal defender
model and high precision the policy is distance-to-mate optimal.
The sidecar holds the exact tablebase (WDL from White's side; DTM in plies,
mate = 0, White-to-move win = 2n-1 for mate in n; fifty-move rule ignored).

## StateSpaceBlock
pi[35,type=float]   # policy vector: one entry per candidate action
s_f0[18084,1,type=int]   # canonical White-to-move position, or WIN/DRAW/FORFEIT
o_m0[18084,1,type=int]   # observed position (exact)
o_m1[4,1,type=int]   # outcome {ongoing, win, draw, forfeit}
u_c0[35,1,type=int]   # legal-move slot (sorted UCI, canonical frame)
A_m0[18084,18084,type=float]   # identity (derived)
A_m1[4,18084,type=float]   # outcome of each state (derived)
B_f0[18084,18084,35,type=float]   # rules generator + defender policy (derived, T-C)
C_m1[4,type=float]
D_f0[18084,type=float]   # uniform over the non-absorbing states (derived)
E[35,type=float]
gamma[1,type=float]
G[pi,type=float]
t[1,type=int]

## Connections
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
G>u_c0

## InitialParameterization
C_m1={(0.0,8.0,-8.0,-16.0)}
E={(0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857,0.02857142857142857)}
gamma={(16.0)}

## Equations
s' ~ B(s, u) = rules(s, u) composed with the defender policy, then canonicalised
G_tau(u|s) = E_{s'}[-ln sigma(C_m1)[o(s')] + V_{tau+1}(s')]
V_tau(s) = sum_u Q_tau(u|s) G_tau(u|s),  absorbing outcomes keep their cost
Q_tau(u|s) = sigma(ln E - gamma G_tau(u|s)) over the legal moves of s

## Time
Dynamic
DiscreteTime=t
ModelTimeHorizon=12

## ActInfOntologyAnnotation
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
t=Time

## ModelParameters
b_tensor_order: next_state_previous_state_action
num_hidden_states: 18084
num_actions: 35
num_timesteps: 12
state_information_gain: excluded
defender_policy: tablebase_optimal

## ChessBinding
chess:family=M4
chess:variant=standard
chess:material=KQvK
chess:rules_oracle=gnn_chess.endgames
chess:rules_oracle_hash=sha256:980134fff162484af7d3bd2966ac3f3a59087f79c4c7c983cf0664e3c111f2db
chess:reference_oracle_hash=sha256:1dec2f5622409677de8f98fcd59196ebdafaaa41b9eb77590c18825bae5ca742
chess:tier=T-B+T-C
chess:encoding=piece_centric
chess:raw_index=((stm*64+wk)*64+bk)*64+x
chess:symmetry=dihedral8
chess:canonical=min_raw_index_over_orbit
chess:states=sidecar_white_to_move_nonterminal,WIN,DRAW,FORFEIT
chess:outcomes=ongoing,win,draw,forfeit
chess:action_encoding=legal_list_sorted_uci_canonical_frame
chess:legality=hard_prior
chess:illegal_action=forfeit
chess:history_policy=ignored(dtm_tablebase,no_fifty_move_rule)
chess:defender_policy=tablebase_optimal
chess:wdl_convention=white_side
chess:dtm_units=plies
chess:dtm_convention=mate_is_0,white_win_in_n_moves_is_2n-1
chess:sidecar=endgame_kqk_m4.sidecar
chess:sidecar_sha256=2da3549cd025c9344d1eb078d289e9417a82fb3064585fa97d4b6f8f49b86cdf
chess:sidecar_schema=gnn-chess-endgame-tablebase/v1
chess:canonical_positions=46137
chess:white_to_move=18081
chess:white_wins=18081
chess:white_draws=0
chess:max_dtm_white_plies=19
chess:black_to_move=28056
chess:black_wins=25160
chess:black_draws=2896
chess:max_dtm_black_plies=20
chess:white_nonterminal=18081
chess:max_white_moves=35

## Footer
EndgameKQKM4

## Signature
Generated by scripts/generate_models.py (gnn_chess.generate.endgames)
