# GNN model: Gardner 5x5 minichess with opponent-type inference

## GNNSection
GardnerMinichessPOMDP

## GNNVersionAndFlags
GNN v1.1

## ModelName
Gardner 5x5 minichess active inference agent

## ModelAnnotation
Gardner minichess model (family M1, representation tier T-C). Hidden factors
s_f0..s_f24 are the 25 squares of the 5x5 board (a1..e5), each with the
13 square values of the standard encoding; s_f25 is the side to move and
s_f26 the halfmove clock in tens (fifty-move draw at bin 10); s_f27 is
the opponent's type (uniform, materialist, positional, tactician) and s_f28 the eventual
outcome from the agent's side. Rules (chess:rules_oracle): classical chess on
5x5 from the position rnbqk/ppppp/5/PPPPP/RNBQK, with no two-square pawn move,
no en passant and no castling (Mhalla and Prost 2013); promotion to queen, rook,
bishop or knight; stalemate, insufficient material, the fifty-move rule and
threefold repetition draw. B_board is the handle of that rules oracle. The
opponent reply o_m27 has a Boltzmann likelihood per type over the legal
replies; o_m28 and the evaluation readout o_m29 carry the preferences, as
in the full-board model. All constants are declared assumptions, not fitted
values. Perft counts are self-computed (no published reference was found).

## StateSpaceBlock
num_legal_moves[218,type=int]   # dynamic legal-move list: 218 is the largest known count
num_board_states[155241020327069966652676273246,type=int]   # joint size of the board factors
pi[218,type=float]   # policy vector: one entry per candidate action
s_f0[13,1,type=int]   # square a1
s_f1[13,1,type=int]   # square b1
s_f2[13,1,type=int]   # square c1
s_f3[13,1,type=int]   # square d1
s_f4[13,1,type=int]   # square e1
s_f5[13,1,type=int]   # square a2
s_f6[13,1,type=int]   # square b2
s_f7[13,1,type=int]   # square c2
s_f8[13,1,type=int]   # square d2
s_f9[13,1,type=int]   # square e2
s_f10[13,1,type=int]   # square a3
s_f11[13,1,type=int]   # square b3
s_f12[13,1,type=int]   # square c3
s_f13[13,1,type=int]   # square d3
s_f14[13,1,type=int]   # square e3
s_f15[13,1,type=int]   # square a4
s_f16[13,1,type=int]   # square b4
s_f17[13,1,type=int]   # square c4
s_f18[13,1,type=int]   # square d4
s_f19[13,1,type=int]   # square e4
s_f20[13,1,type=int]   # square a5
s_f21[13,1,type=int]   # square b5
s_f22[13,1,type=int]   # square c5
s_f23[13,1,type=int]   # square d5
s_f24[13,1,type=int]   # square e5
s_f25[2,1,type=int]   # side to move
s_f26[11,1,type=int]  # halfmove clock // 10
s_f27[4,1,type=int]   # opponent type
s_f28[3,1,type=int]   # eventual outcome {loss, draw, win}
o_m0[13,1,type=int]
o_m1[13,1,type=int]
o_m2[13,1,type=int]
o_m3[13,1,type=int]
o_m4[13,1,type=int]
o_m5[13,1,type=int]
o_m6[13,1,type=int]
o_m7[13,1,type=int]
o_m8[13,1,type=int]
o_m9[13,1,type=int]
o_m10[13,1,type=int]
o_m11[13,1,type=int]
o_m12[13,1,type=int]
o_m13[13,1,type=int]
o_m14[13,1,type=int]
o_m15[13,1,type=int]
o_m16[13,1,type=int]
o_m17[13,1,type=int]
o_m18[13,1,type=int]
o_m19[13,1,type=int]
o_m20[13,1,type=int]
o_m21[13,1,type=int]
o_m22[13,1,type=int]
o_m23[13,1,type=int]
o_m24[13,1,type=int]
o_m25[2,1,type=int]
o_m26[11,1,type=int]
o_m27[num_legal_moves,1,type=int]   # opponent's reply (sorted-UCI legal list)
o_m28[3,1,type=int]
o_m29[41,1,type=int]   # evaluation readout bin
u_c0[num_legal_moves,1,type=int]
A_sq[13,13,type=float]
A_m25[2,2,type=float]
A_m26[11,11,type=float]
A_m27[num_legal_moves,4,type=float]   # oracle-derived Boltzmann reply likelihood
A_m28[3,3,type=float]
A_m29[41,num_board_states,type=float]
B_board[num_legal_moves,type=float]   # TransitionOracle handle
B_f27[4,4,1,type=float]
B_f28[3,3,1,type=float]
C_m28[3,type=float]
C_m29[41,type=float]
eval_bins[41,type=float]
D_f27[4,type=float]
E[num_legal_moves,type=float]
beta_opp[4,type=float]
W_opp[4,5,type=float]
W_eval[5,type=float]
k_eval[1,type=float]
draw_band[1,type=float]
gamma[1,type=float]
G[pi,type=float]
t[1,type=int]

## Connections
s_f0-A_sq
A_sq-o_m0
s_f1-A_sq
A_sq-o_m1
s_f2-A_sq
A_sq-o_m2
s_f3-A_sq
A_sq-o_m3
s_f4-A_sq
A_sq-o_m4
s_f5-A_sq
A_sq-o_m5
s_f6-A_sq
A_sq-o_m6
s_f7-A_sq
A_sq-o_m7
s_f8-A_sq
A_sq-o_m8
s_f9-A_sq
A_sq-o_m9
s_f10-A_sq
A_sq-o_m10
s_f11-A_sq
A_sq-o_m11
s_f12-A_sq
A_sq-o_m12
s_f13-A_sq
A_sq-o_m13
s_f14-A_sq
A_sq-o_m14
s_f15-A_sq
A_sq-o_m15
s_f16-A_sq
A_sq-o_m16
s_f17-A_sq
A_sq-o_m17
s_f18-A_sq
A_sq-o_m18
s_f19-A_sq
A_sq-o_m19
s_f20-A_sq
A_sq-o_m20
s_f21-A_sq
A_sq-o_m21
s_f22-A_sq
A_sq-o_m22
s_f23-A_sq
A_sq-o_m23
s_f24-A_sq
A_sq-o_m24
s_f25-A_m25
A_m25-o_m25
s_f26-A_m26
A_m26-o_m26
s_f0-B_board
s_f1-B_board
s_f2-B_board
s_f3-B_board
s_f4-B_board
s_f5-B_board
s_f6-B_board
s_f7-B_board
s_f8-B_board
s_f9-B_board
s_f10-B_board
s_f11-B_board
s_f12-B_board
s_f13-B_board
s_f14-B_board
s_f15-B_board
s_f16-B_board
s_f17-B_board
s_f18-B_board
s_f19-B_board
s_f20-B_board
s_f21-B_board
s_f22-B_board
s_f23-B_board
s_f24-B_board
s_f25-B_board
s_f26-B_board
u_c0-B_board
B_board>s_f0
B_board>s_f1
B_board>s_f2
B_board>s_f3
B_board>s_f4
B_board>s_f5
B_board>s_f6
B_board>s_f7
B_board>s_f8
B_board>s_f9
B_board>s_f10
B_board>s_f11
B_board>s_f12
B_board>s_f13
B_board>s_f14
B_board>s_f15
B_board>s_f16
B_board>s_f17
B_board>s_f18
B_board>s_f19
B_board>s_f20
B_board>s_f21
B_board>s_f22
B_board>s_f23
B_board>s_f24
B_board>s_f25
B_board>s_f26
s_f27-B_f27
B_f27>s_f27
D_f27-s_f27
s_f0-A_m27
s_f1-A_m27
s_f2-A_m27
s_f3-A_m27
s_f4-A_m27
s_f5-A_m27
s_f6-A_m27
s_f7-A_m27
s_f8-A_m27
s_f9-A_m27
s_f10-A_m27
s_f11-A_m27
s_f12-A_m27
s_f13-A_m27
s_f14-A_m27
s_f15-A_m27
s_f16-A_m27
s_f17-A_m27
s_f18-A_m27
s_f19-A_m27
s_f20-A_m27
s_f21-A_m27
s_f22-A_m27
s_f23-A_m27
s_f24-A_m27
s_f25-A_m27
s_f26-A_m27
s_f27-A_m27
A_m27-o_m27
beta_opp>A_m27
W_opp>A_m27
s_f0>s_f28
s_f1>s_f28
s_f2>s_f28
s_f3>s_f28
s_f4>s_f28
s_f5>s_f28
s_f6>s_f28
s_f7>s_f28
s_f8>s_f28
s_f9>s_f28
s_f10>s_f28
s_f11>s_f28
s_f12>s_f28
s_f13>s_f28
s_f14>s_f28
s_f15>s_f28
s_f16>s_f28
s_f17>s_f28
s_f18>s_f28
s_f19>s_f28
s_f20>s_f28
s_f21>s_f28
s_f22>s_f28
s_f23>s_f28
s_f24>s_f28
s_f25>s_f28
s_f26>s_f28
W_eval>s_f28
k_eval>s_f28
draw_band>s_f28
s_f28-B_f28
B_f28>s_f28
s_f28-A_m28
A_m28-o_m28
s_f0-A_m29
s_f1-A_m29
s_f2-A_m29
s_f3-A_m29
s_f4-A_m29
s_f5-A_m29
s_f6-A_m29
s_f7-A_m29
s_f8-A_m29
s_f9-A_m29
s_f10-A_m29
s_f11-A_m29
s_f12-A_m29
s_f13-A_m29
s_f14-A_m29
s_f15-A_m29
s_f16-A_m29
s_f17-A_m29
s_f18-A_m29
s_f19-A_m29
s_f20-A_m29
s_f21-A_m29
s_f22-A_m29
s_f23-A_m29
s_f24-A_m29
s_f25-A_m29
s_f26-A_m29
A_m29-o_m29
W_eval>A_m29
eval_bins>A_m29
t-s_f25
E>G
C_m28>G
C_m29>G
gamma>G
G>u_c0

## InitialParameterization
A_sq={
  (1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0)
}
A_m25={
  (1.0,0.0),
  (0.0,1.0)
}
A_m26={
  (1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0)
}
A_m28={
  (1.0,0.0,0.0),
  (0.0,1.0,0.0),
  (0.0,0.0,1.0)
}
B_f27={
  ((1.0),(0.0),(0.0),(0.0)),
  ((0.0),(1.0),(0.0),(0.0)),
  ((0.0),(0.0),(1.0),(0.0)),
  ((0.0),(0.0),(0.0),(1.0))
}
B_f28={
  ((1.0),(0.0),(0.0)),
  ((0.0),(1.0),(0.0)),
  ((0.0),(0.0),(1.0))
}
C_m28={(-8.0,0.0,8.0)}
C_m29={(-3.0,-2.85,-2.6999999999999997,-2.55,-2.4,-2.25,-2.1,-1.95,-1.7999999999999998,-1.65,-1.5,-1.3499999999999999,-1.2,-1.05,-0.8999999999999999,-0.75,-0.6,-0.44999999999999996,-0.3,-0.15,0.0,0.15,0.3,0.44999999999999996,0.6,0.75,0.8999999999999999,1.05,1.2,1.3499999999999999,1.5,1.65,1.7999999999999998,1.95,2.1,2.25,2.4,2.55,2.6999999999999997,2.85,3.0)}
eval_bins={(-10.0,-9.5,-9.0,-8.5,-8.0,-7.5,-7.0,-6.5,-6.0,-5.5,-5.0,-4.5,-4.0,-3.5,-3.0,-2.5,-2.0,-1.5,-1.0,-0.5,0.0,0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0,5.5,6.0,6.5,7.0,7.5,8.0,8.5,9.0,9.5,10.0)}
D_f27={(0.25,0.25,0.25,0.25)}
beta_opp={(0.0,3.0,3.0,3.0)}
W_opp={
  (0.0,0.0,0.0,0.0,0.0),
  (1.0,0.0,0.0,0.0,0.0),
  (1.0,1.0,1.0,0.0,0.0),
  (1.0,1.0,1.0,1.0,1.0)
}
W_eval={(1.0,1.0,1.0,1.0,1.0)}
k_eval={(0.6)}
draw_band={(0.5)}
gamma={(16.0)}

## Equations
s' = oracle(s, u)   (Gardner minichess rules; refuses illegal u)
P(o_m27 = r | s, k) = softmax_r(beta_opp[k] * sign(mover) * W_opp[k] . features(s . r))
q(k) <- q(k) P(o_m27 = r | s, k) / Z   after each opponent move
G(u) = E_Q[-ln sigma(C_m28)] + E_Q[-ln sigma(C_m29)] - I(s_f27; o_m27 | u) + E_r[sum_u' Q(u') G(u')]
Q(u) = sigma(ln E - gamma G(u)),  E uniform over oracle-legal moves

## Time
Dynamic
DiscreteTime=t
ModelTimeHorizon=2

## ActInfOntologyAnnotation
s_f0=HiddenState
s_f1=HiddenState
s_f2=HiddenState
s_f3=HiddenState
s_f4=HiddenState
s_f5=HiddenState
s_f6=HiddenState
s_f7=HiddenState
s_f8=HiddenState
s_f9=HiddenState
s_f10=HiddenState
s_f11=HiddenState
s_f12=HiddenState
s_f13=HiddenState
s_f14=HiddenState
s_f15=HiddenState
s_f16=HiddenState
s_f17=HiddenState
s_f18=HiddenState
s_f19=HiddenState
s_f20=HiddenState
s_f21=HiddenState
s_f22=HiddenState
s_f23=HiddenState
s_f24=HiddenState
s_f25=HiddenState
s_f26=HiddenState
s_f27=HiddenState
s_f28=HiddenState
o_m0=Observation
o_m1=Observation
o_m2=Observation
o_m3=Observation
o_m4=Observation
o_m5=Observation
o_m6=Observation
o_m7=Observation
o_m8=Observation
o_m9=Observation
o_m10=Observation
o_m11=Observation
o_m12=Observation
o_m13=Observation
o_m14=Observation
o_m15=Observation
o_m16=Observation
o_m17=Observation
o_m18=Observation
o_m19=Observation
o_m20=Observation
o_m21=Observation
o_m22=Observation
o_m23=Observation
o_m24=Observation
o_m25=Observation
o_m26=Observation
o_m27=Observation
o_m28=Observation
o_m29=Observation
u_c0=Action
A_sq=LikelihoodMatrix
A_m25=LikelihoodMatrix
A_m26=LikelihoodMatrix
A_m27=LikelihoodMatrix
A_m28=LikelihoodMatrix
A_m29=LikelihoodMatrix
B_board=TransitionMatrix
B_f27=TransitionMatrix
B_f28=TransitionMatrix
C_m28=LogPreferenceVector
C_m29=LogPreferenceVector
D_f27=Prior
E=Habit
beta_opp=Precision
gamma=Precision
pi=PolicyVector
G=ExpectedFreeEnergy
t=Time

## ModelParameters
b_tensor_order: next_state_previous_state_action
num_factors: 29
num_modalities: 30
horizon_plies: 2
beam_width: 4
reply_beam: 4
candidate_limit: 0
candidate_generator: uniform_legal
search: sophisticated_beam
action_selection: map
state_information_gain: excluded

## ChessBinding
chess:family=M1
chess:variant=gardner_5x5
chess:board=5x5
chess:start_fen=rnbqk/ppppp/5/PPPPP/RNBQK w - - 0 1
chess:rules_oracle=gnn_chess.variants.minichess
chess:rules_oracle_hash=sha256:e769f55c3cab7cbd64eb94fa5f5e1294da22f653c6d7e0b1b9196ba4654cde9a
chess:rules=classical_without_double_push_en_passant_castling(Mhalla_Prost_2013)
chess:promotions=q,r,b,n
chess:tier=T-C
chess:encoding=square_factor
chess:squares=a1,b1,c1,d1,e1,a2,b2,c2,d2,e2,a3,b3,c3,d3,e3,a4,b4,c4,d4,e4,a5,b5,c5,d5,e5
chess:square_values=empty,wP,wN,wB,wR,wQ,wK,bP,bN,bB,bR,bQ,bK
chess:clock_encoding=halfmove_div_10_cap_10
chess:history_policy=oracle_adjudicated
chess:action_encoding=legal_list_sorted_uci
chess:dynamic_dimensions=num_legal_moves
chess:legality=hard_prior
chess:transition=oracle(deterministic_rules,pure,illegal_action=refuse)
chess:perft=7,53,506,4775
chess:perft_provenance=self_computed
chess:features=material,piece_square,mobility,threats,mop_up
chess:opponent_types=uniform,materialist,positional,tactician
chess:opponent_likelihood=boltzmann(beta_opp,W_opp)
chess:outcome_model=logistic(W_eval,k_eval,draw_band)
chess:eval_readout=linear_interpolation(eval_bins)
chess:outcomes=loss,draw,win
chess:theory_of_mind_depth=0
chess:focal_color=either

## Footer
GardnerMinichessPOMDP

## Signature
Generated by scripts/generate_models.py (gnn_chess.generate.minichess)
