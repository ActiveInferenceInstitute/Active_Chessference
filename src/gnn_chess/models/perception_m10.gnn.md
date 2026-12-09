# GNN model: perceptual full-board chess with noisy square observations

## GNNSection
ChessPerceptualBoardPOMDP

## GNNVersionAndFlags
GNN v1.1

## ModelName
Perceptual full-board chess agent with noisy square observations

## ModelAnnotation
Perceptual full-board chess model (family M10, built on M5 + M6, tier T-C). Hidden
factors s_f0..s_f63 are the 64 squares (a1..h8), each with 13 values (empty,
then white and black pawn, knight, bishop, rook, queen, king). s_f64..s_f67 are
the side to move, the castling-rights bitmask (K=1, Q=2, k=4, q=8), the en passant
file and the halfmove clock in tens (fifty-move rule at bin 10). s_f68 is the
opponent's type (uniform, materialist, positional, tactician); s_f69 is the game's eventual
outcome from the agent's side (loss, draw, win).
Every square is observed through one tied likelihood A_sq. Here A_sq is the
declared synthetic camera confusion matrix with noise 0.1 (gnn_chess.perception.camera):
a piece is read correctly with probability 1 - noise, otherwise as the same
piece in the other colour, a similar shape or an empty square; an empty square
is sometimes read as a pawn. The board is therefore a hidden state and the
opponent's reply is inferred exactly over the oracle's legal replies:
P(r | o) is proportional to P(r) times the product over squares of
A_sq[o_sq, board_r(sq)]. Every other declaration equals the full-board model.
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
excluded (ModelParameters state_information_gain), see docs/theory.md.

## StateSpaceBlock
num_legal_moves[218,type=int]   # dynamic legal-move list: 218 is the largest known count
num_board_states[621097413332651080311530121021857136864509591053038815083824173452244708448,type=int]   # joint size of the board factors
pi[218,type=float]   # policy vector: one entry per candidate action
s_f0[13,1,type=int]   # square a1
s_f1[13,1,type=int]   # square b1
s_f2[13,1,type=int]   # square c1
s_f3[13,1,type=int]   # square d1
s_f4[13,1,type=int]   # square e1
s_f5[13,1,type=int]   # square f1
s_f6[13,1,type=int]   # square g1
s_f7[13,1,type=int]   # square h1
s_f8[13,1,type=int]   # square a2
s_f9[13,1,type=int]   # square b2
s_f10[13,1,type=int]   # square c2
s_f11[13,1,type=int]   # square d2
s_f12[13,1,type=int]   # square e2
s_f13[13,1,type=int]   # square f2
s_f14[13,1,type=int]   # square g2
s_f15[13,1,type=int]   # square h2
s_f16[13,1,type=int]   # square a3
s_f17[13,1,type=int]   # square b3
s_f18[13,1,type=int]   # square c3
s_f19[13,1,type=int]   # square d3
s_f20[13,1,type=int]   # square e3
s_f21[13,1,type=int]   # square f3
s_f22[13,1,type=int]   # square g3
s_f23[13,1,type=int]   # square h3
s_f24[13,1,type=int]   # square a4
s_f25[13,1,type=int]   # square b4
s_f26[13,1,type=int]   # square c4
s_f27[13,1,type=int]   # square d4
s_f28[13,1,type=int]   # square e4
s_f29[13,1,type=int]   # square f4
s_f30[13,1,type=int]   # square g4
s_f31[13,1,type=int]   # square h4
s_f32[13,1,type=int]   # square a5
s_f33[13,1,type=int]   # square b5
s_f34[13,1,type=int]   # square c5
s_f35[13,1,type=int]   # square d5
s_f36[13,1,type=int]   # square e5
s_f37[13,1,type=int]   # square f5
s_f38[13,1,type=int]   # square g5
s_f39[13,1,type=int]   # square h5
s_f40[13,1,type=int]   # square a6
s_f41[13,1,type=int]   # square b6
s_f42[13,1,type=int]   # square c6
s_f43[13,1,type=int]   # square d6
s_f44[13,1,type=int]   # square e6
s_f45[13,1,type=int]   # square f6
s_f46[13,1,type=int]   # square g6
s_f47[13,1,type=int]   # square h6
s_f48[13,1,type=int]   # square a7
s_f49[13,1,type=int]   # square b7
s_f50[13,1,type=int]   # square c7
s_f51[13,1,type=int]   # square d7
s_f52[13,1,type=int]   # square e7
s_f53[13,1,type=int]   # square f7
s_f54[13,1,type=int]   # square g7
s_f55[13,1,type=int]   # square h7
s_f56[13,1,type=int]   # square a8
s_f57[13,1,type=int]   # square b8
s_f58[13,1,type=int]   # square c8
s_f59[13,1,type=int]   # square d8
s_f60[13,1,type=int]   # square e8
s_f61[13,1,type=int]   # square f8
s_f62[13,1,type=int]   # square g8
s_f63[13,1,type=int]   # square h8
s_f64[2,1,type=int]   # side to move {white, black}
s_f65[16,1,type=int]  # castling rights bitmask
s_f66[9,1,type=int]   # en passant file {none, a..h}
s_f67[11,1,type=int]  # halfmove clock // 10, capped at 10
s_f68[4,1,type=int]   # opponent type
s_f69[3,1,type=int]   # eventual outcome {loss, draw, win}
o_m0[13,1,type=int]   # observed square a1
o_m1[13,1,type=int]   # observed square b1
o_m2[13,1,type=int]   # observed square c1
o_m3[13,1,type=int]   # observed square d1
o_m4[13,1,type=int]   # observed square e1
o_m5[13,1,type=int]   # observed square f1
o_m6[13,1,type=int]   # observed square g1
o_m7[13,1,type=int]   # observed square h1
o_m8[13,1,type=int]   # observed square a2
o_m9[13,1,type=int]   # observed square b2
o_m10[13,1,type=int]   # observed square c2
o_m11[13,1,type=int]   # observed square d2
o_m12[13,1,type=int]   # observed square e2
o_m13[13,1,type=int]   # observed square f2
o_m14[13,1,type=int]   # observed square g2
o_m15[13,1,type=int]   # observed square h2
o_m16[13,1,type=int]   # observed square a3
o_m17[13,1,type=int]   # observed square b3
o_m18[13,1,type=int]   # observed square c3
o_m19[13,1,type=int]   # observed square d3
o_m20[13,1,type=int]   # observed square e3
o_m21[13,1,type=int]   # observed square f3
o_m22[13,1,type=int]   # observed square g3
o_m23[13,1,type=int]   # observed square h3
o_m24[13,1,type=int]   # observed square a4
o_m25[13,1,type=int]   # observed square b4
o_m26[13,1,type=int]   # observed square c4
o_m27[13,1,type=int]   # observed square d4
o_m28[13,1,type=int]   # observed square e4
o_m29[13,1,type=int]   # observed square f4
o_m30[13,1,type=int]   # observed square g4
o_m31[13,1,type=int]   # observed square h4
o_m32[13,1,type=int]   # observed square a5
o_m33[13,1,type=int]   # observed square b5
o_m34[13,1,type=int]   # observed square c5
o_m35[13,1,type=int]   # observed square d5
o_m36[13,1,type=int]   # observed square e5
o_m37[13,1,type=int]   # observed square f5
o_m38[13,1,type=int]   # observed square g5
o_m39[13,1,type=int]   # observed square h5
o_m40[13,1,type=int]   # observed square a6
o_m41[13,1,type=int]   # observed square b6
o_m42[13,1,type=int]   # observed square c6
o_m43[13,1,type=int]   # observed square d6
o_m44[13,1,type=int]   # observed square e6
o_m45[13,1,type=int]   # observed square f6
o_m46[13,1,type=int]   # observed square g6
o_m47[13,1,type=int]   # observed square h6
o_m48[13,1,type=int]   # observed square a7
o_m49[13,1,type=int]   # observed square b7
o_m50[13,1,type=int]   # observed square c7
o_m51[13,1,type=int]   # observed square d7
o_m52[13,1,type=int]   # observed square e7
o_m53[13,1,type=int]   # observed square f7
o_m54[13,1,type=int]   # observed square g7
o_m55[13,1,type=int]   # observed square h7
o_m56[13,1,type=int]   # observed square a8
o_m57[13,1,type=int]   # observed square b8
o_m58[13,1,type=int]   # observed square c8
o_m59[13,1,type=int]   # observed square d8
o_m60[13,1,type=int]   # observed square e8
o_m61[13,1,type=int]   # observed square f8
o_m62[13,1,type=int]   # observed square g8
o_m63[13,1,type=int]   # observed square h8
o_m64[2,1,type=int]
o_m65[16,1,type=int]
o_m66[9,1,type=int]
o_m67[11,1,type=int]
o_m68[num_legal_moves,1,type=int]   # opponent's reply (sorted-UCI legal list)
o_m69[3,1,type=int]   # observed result at game end
o_m70[161,1,type=int]   # evaluation readout bin
u_c0[num_legal_moves,1,type=int]   # agent move (sorted-UCI legal list)
A_sq[13,13,type=float]   # tied per-square likelihood
A_m64[2,2,type=float]
A_m65[16,16,type=float]
A_m66[9,9,type=float]
A_m67[11,11,type=float]
A_m68[num_legal_moves,4,type=float]   # oracle-derived Boltzmann reply likelihood
A_m69[3,3,type=float]
A_m70[161,num_board_states,type=float]   # oracle readout of W_eval . features
B_board[num_legal_moves,type=float]   # TransitionOracle handle (no dense tensor)
B_f68[4,4,1,type=float]
B_f69[3,3,1,type=float]
C_m69[3,type=float]
C_m70[161,type=float]
eval_bins[161,type=float]   # readout bin centres (pawns)
D_f68[4,type=float]
E[num_legal_moves,type=float]   # habit: uniform over legal moves (hard legality prior)
beta_opp[4,type=float]
W_opp[4,7,type=float]
W_eval[7,type=float]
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
s_f25-A_sq
A_sq-o_m25
s_f26-A_sq
A_sq-o_m26
s_f27-A_sq
A_sq-o_m27
s_f28-A_sq
A_sq-o_m28
s_f29-A_sq
A_sq-o_m29
s_f30-A_sq
A_sq-o_m30
s_f31-A_sq
A_sq-o_m31
s_f32-A_sq
A_sq-o_m32
s_f33-A_sq
A_sq-o_m33
s_f34-A_sq
A_sq-o_m34
s_f35-A_sq
A_sq-o_m35
s_f36-A_sq
A_sq-o_m36
s_f37-A_sq
A_sq-o_m37
s_f38-A_sq
A_sq-o_m38
s_f39-A_sq
A_sq-o_m39
s_f40-A_sq
A_sq-o_m40
s_f41-A_sq
A_sq-o_m41
s_f42-A_sq
A_sq-o_m42
s_f43-A_sq
A_sq-o_m43
s_f44-A_sq
A_sq-o_m44
s_f45-A_sq
A_sq-o_m45
s_f46-A_sq
A_sq-o_m46
s_f47-A_sq
A_sq-o_m47
s_f48-A_sq
A_sq-o_m48
s_f49-A_sq
A_sq-o_m49
s_f50-A_sq
A_sq-o_m50
s_f51-A_sq
A_sq-o_m51
s_f52-A_sq
A_sq-o_m52
s_f53-A_sq
A_sq-o_m53
s_f54-A_sq
A_sq-o_m54
s_f55-A_sq
A_sq-o_m55
s_f56-A_sq
A_sq-o_m56
s_f57-A_sq
A_sq-o_m57
s_f58-A_sq
A_sq-o_m58
s_f59-A_sq
A_sq-o_m59
s_f60-A_sq
A_sq-o_m60
s_f61-A_sq
A_sq-o_m61
s_f62-A_sq
A_sq-o_m62
s_f63-A_sq
A_sq-o_m63
s_f64-A_m64
A_m64-o_m64
s_f65-A_m65
A_m65-o_m65
s_f66-A_m66
A_m66-o_m66
s_f67-A_m67
A_m67-o_m67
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
s_f27-B_board
s_f28-B_board
s_f29-B_board
s_f30-B_board
s_f31-B_board
s_f32-B_board
s_f33-B_board
s_f34-B_board
s_f35-B_board
s_f36-B_board
s_f37-B_board
s_f38-B_board
s_f39-B_board
s_f40-B_board
s_f41-B_board
s_f42-B_board
s_f43-B_board
s_f44-B_board
s_f45-B_board
s_f46-B_board
s_f47-B_board
s_f48-B_board
s_f49-B_board
s_f50-B_board
s_f51-B_board
s_f52-B_board
s_f53-B_board
s_f54-B_board
s_f55-B_board
s_f56-B_board
s_f57-B_board
s_f58-B_board
s_f59-B_board
s_f60-B_board
s_f61-B_board
s_f62-B_board
s_f63-B_board
s_f64-B_board
s_f65-B_board
s_f66-B_board
s_f67-B_board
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
B_board>s_f27
B_board>s_f28
B_board>s_f29
B_board>s_f30
B_board>s_f31
B_board>s_f32
B_board>s_f33
B_board>s_f34
B_board>s_f35
B_board>s_f36
B_board>s_f37
B_board>s_f38
B_board>s_f39
B_board>s_f40
B_board>s_f41
B_board>s_f42
B_board>s_f43
B_board>s_f44
B_board>s_f45
B_board>s_f46
B_board>s_f47
B_board>s_f48
B_board>s_f49
B_board>s_f50
B_board>s_f51
B_board>s_f52
B_board>s_f53
B_board>s_f54
B_board>s_f55
B_board>s_f56
B_board>s_f57
B_board>s_f58
B_board>s_f59
B_board>s_f60
B_board>s_f61
B_board>s_f62
B_board>s_f63
B_board>s_f64
B_board>s_f65
B_board>s_f66
B_board>s_f67
s_f68-B_f68
B_f68>s_f68
D_f68-s_f68
s_f0-A_m68
s_f1-A_m68
s_f2-A_m68
s_f3-A_m68
s_f4-A_m68
s_f5-A_m68
s_f6-A_m68
s_f7-A_m68
s_f8-A_m68
s_f9-A_m68
s_f10-A_m68
s_f11-A_m68
s_f12-A_m68
s_f13-A_m68
s_f14-A_m68
s_f15-A_m68
s_f16-A_m68
s_f17-A_m68
s_f18-A_m68
s_f19-A_m68
s_f20-A_m68
s_f21-A_m68
s_f22-A_m68
s_f23-A_m68
s_f24-A_m68
s_f25-A_m68
s_f26-A_m68
s_f27-A_m68
s_f28-A_m68
s_f29-A_m68
s_f30-A_m68
s_f31-A_m68
s_f32-A_m68
s_f33-A_m68
s_f34-A_m68
s_f35-A_m68
s_f36-A_m68
s_f37-A_m68
s_f38-A_m68
s_f39-A_m68
s_f40-A_m68
s_f41-A_m68
s_f42-A_m68
s_f43-A_m68
s_f44-A_m68
s_f45-A_m68
s_f46-A_m68
s_f47-A_m68
s_f48-A_m68
s_f49-A_m68
s_f50-A_m68
s_f51-A_m68
s_f52-A_m68
s_f53-A_m68
s_f54-A_m68
s_f55-A_m68
s_f56-A_m68
s_f57-A_m68
s_f58-A_m68
s_f59-A_m68
s_f60-A_m68
s_f61-A_m68
s_f62-A_m68
s_f63-A_m68
s_f64-A_m68
s_f65-A_m68
s_f66-A_m68
s_f67-A_m68
s_f68-A_m68
A_m68-o_m68
beta_opp>A_m68
W_opp>A_m68
s_f0>s_f69
s_f1>s_f69
s_f2>s_f69
s_f3>s_f69
s_f4>s_f69
s_f5>s_f69
s_f6>s_f69
s_f7>s_f69
s_f8>s_f69
s_f9>s_f69
s_f10>s_f69
s_f11>s_f69
s_f12>s_f69
s_f13>s_f69
s_f14>s_f69
s_f15>s_f69
s_f16>s_f69
s_f17>s_f69
s_f18>s_f69
s_f19>s_f69
s_f20>s_f69
s_f21>s_f69
s_f22>s_f69
s_f23>s_f69
s_f24>s_f69
s_f25>s_f69
s_f26>s_f69
s_f27>s_f69
s_f28>s_f69
s_f29>s_f69
s_f30>s_f69
s_f31>s_f69
s_f32>s_f69
s_f33>s_f69
s_f34>s_f69
s_f35>s_f69
s_f36>s_f69
s_f37>s_f69
s_f38>s_f69
s_f39>s_f69
s_f40>s_f69
s_f41>s_f69
s_f42>s_f69
s_f43>s_f69
s_f44>s_f69
s_f45>s_f69
s_f46>s_f69
s_f47>s_f69
s_f48>s_f69
s_f49>s_f69
s_f50>s_f69
s_f51>s_f69
s_f52>s_f69
s_f53>s_f69
s_f54>s_f69
s_f55>s_f69
s_f56>s_f69
s_f57>s_f69
s_f58>s_f69
s_f59>s_f69
s_f60>s_f69
s_f61>s_f69
s_f62>s_f69
s_f63>s_f69
s_f64>s_f69
s_f65>s_f69
s_f66>s_f69
s_f67>s_f69
W_eval>s_f69
k_eval>s_f69
draw_band>s_f69
s_f69-B_f69
B_f69>s_f69
s_f69-A_m69
A_m69-o_m69
s_f0-A_m70
s_f1-A_m70
s_f2-A_m70
s_f3-A_m70
s_f4-A_m70
s_f5-A_m70
s_f6-A_m70
s_f7-A_m70
s_f8-A_m70
s_f9-A_m70
s_f10-A_m70
s_f11-A_m70
s_f12-A_m70
s_f13-A_m70
s_f14-A_m70
s_f15-A_m70
s_f16-A_m70
s_f17-A_m70
s_f18-A_m70
s_f19-A_m70
s_f20-A_m70
s_f21-A_m70
s_f22-A_m70
s_f23-A_m70
s_f24-A_m70
s_f25-A_m70
s_f26-A_m70
s_f27-A_m70
s_f28-A_m70
s_f29-A_m70
s_f30-A_m70
s_f31-A_m70
s_f32-A_m70
s_f33-A_m70
s_f34-A_m70
s_f35-A_m70
s_f36-A_m70
s_f37-A_m70
s_f38-A_m70
s_f39-A_m70
s_f40-A_m70
s_f41-A_m70
s_f42-A_m70
s_f43-A_m70
s_f44-A_m70
s_f45-A_m70
s_f46-A_m70
s_f47-A_m70
s_f48-A_m70
s_f49-A_m70
s_f50-A_m70
s_f51-A_m70
s_f52-A_m70
s_f53-A_m70
s_f54-A_m70
s_f55-A_m70
s_f56-A_m70
s_f57-A_m70
s_f58-A_m70
s_f59-A_m70
s_f60-A_m70
s_f61-A_m70
s_f62-A_m70
s_f63-A_m70
s_f64-A_m70
s_f65-A_m70
s_f66-A_m70
s_f67-A_m70
A_m70-o_m70
W_eval>A_m70
eval_bins>A_m70
t-s_f64
E>G
C_m69>G
C_m70>G
gamma>G
G>u_c0

## InitialParameterization
A_sq={
  (0.95,0.020000000000000004,0.020000000000000004,0.020000000000000004,0.020000000000000004,0.020000000000000004,0.020000000000000004,0.020000000000000004,0.020000000000000004,0.020000000000000004,0.020000000000000004,0.020000000000000004,0.020000000000000004),
  (0.025,0.9,0.0,0.020000000000000004,0.0,0.0,0.0,0.04000000000000001,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.9,0.020000000000000004,0.0,0.0,0.0,0.0,0.04000000000000001,0.0,0.0,0.0,0.0),
  (0.0,0.04000000000000001,0.04000000000000001,0.9,0.0,0.0,0.0,0.0,0.0,0.04000000000000001,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.9,0.020000000000000004,0.0,0.0,0.0,0.0,0.04000000000000001,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.04000000000000001,0.9,0.04000000000000001,0.0,0.0,0.0,0.0,0.04000000000000001,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.020000000000000004,0.9,0.0,0.0,0.0,0.0,0.0,0.04000000000000001),
  (0.025,0.04000000000000001,0.0,0.0,0.0,0.0,0.0,0.9,0.0,0.020000000000000004,0.0,0.0,0.0),
  (0.0,0.0,0.04000000000000001,0.0,0.0,0.0,0.0,0.0,0.9,0.020000000000000004,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.04000000000000001,0.0,0.0,0.0,0.04000000000000001,0.04000000000000001,0.9,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.04000000000000001,0.0,0.0,0.0,0.0,0.0,0.9,0.020000000000000004,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.04000000000000001,0.0,0.0,0.0,0.0,0.04000000000000001,0.9,0.04000000000000001),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.04000000000000001,0.0,0.0,0.0,0.0,0.020000000000000004,0.9)
}
A_m64={
  (1.0,0.0),
  (0.0,1.0)
}
A_m65={
  (1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0)
}
A_m66={
  (1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0,0.0),
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0)
}
A_m67={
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
A_m69={
  (1.0,0.0,0.0),
  (0.0,1.0,0.0),
  (0.0,0.0,1.0)
}
B_f68={
  ((1.0),(0.0),(0.0),(0.0)),
  ((0.0),(1.0),(0.0),(0.0)),
  ((0.0),(0.0),(1.0),(0.0)),
  ((0.0),(0.0),(0.0),(1.0))
}
B_f69={
  ((1.0),(0.0),(0.0)),
  ((0.0),(1.0),(0.0)),
  ((0.0),(0.0),(1.0))
}
C_m69={(-8.0,0.0,8.0)}
C_m70={(-12.0,-11.85,-11.7,-11.549999999999999,-11.4,-11.25,-11.1,-10.95,-10.799999999999999,-10.65,-10.5,-10.35,-10.2,-10.049999999999999,-9.9,-9.75,-9.6,-9.45,-9.299999999999999,-9.15,-9.0,-8.85,-8.7,-8.549999999999999,-8.4,-8.25,-8.1,-7.949999999999999,-7.8,-7.6499999999999995,-7.5,-7.35,-7.199999999999999,-7.05,-6.8999999999999995,-6.75,-6.6,-6.45,-6.3,-6.1499999999999995,-6.0,-5.85,-5.7,-5.55,-5.3999999999999995,-5.25,-5.1,-4.95,-4.8,-4.6499999999999995,-4.5,-4.35,-4.2,-4.05,-3.9,-3.75,-3.5999999999999996,-3.4499999999999997,-3.3,-3.15,-3.0,-2.85,-2.6999999999999997,-2.55,-2.4,-2.25,-2.1,-1.95,-1.7999999999999998,-1.65,-1.5,-1.3499999999999999,-1.2,-1.05,-0.8999999999999999,-0.75,-0.6,-0.44999999999999996,-0.3,-0.15,0.0,0.15,0.3,0.44999999999999996,0.6,0.75,0.8999999999999999,1.05,1.2,1.3499999999999999,1.5,1.65,1.7999999999999998,1.95,2.1,2.25,2.4,2.55,2.6999999999999997,2.85,3.0,3.15,3.3,3.4499999999999997,3.5999999999999996,3.75,3.9,4.05,4.2,4.35,4.5,4.6499999999999995,4.8,4.95,5.1,5.25,5.3999999999999995,5.55,5.7,5.85,6.0,6.1499999999999995,6.3,6.45,6.6,6.75,6.8999999999999995,7.05,7.199999999999999,7.35,7.5,7.6499999999999995,7.8,7.949999999999999,8.1,8.25,8.4,8.549999999999999,8.7,8.85,9.0,9.15,9.299999999999999,9.45,9.6,9.75,9.9,10.049999999999999,10.2,10.35,10.5,10.65,10.799999999999999,10.95,11.1,11.25,11.4,11.549999999999999,11.7,11.85,12.0)}
eval_bins={(-40.0,-39.5,-39.0,-38.5,-38.0,-37.5,-37.0,-36.5,-36.0,-35.5,-35.0,-34.5,-34.0,-33.5,-33.0,-32.5,-32.0,-31.5,-31.0,-30.5,-30.0,-29.5,-29.0,-28.5,-28.0,-27.5,-27.0,-26.5,-26.0,-25.5,-25.0,-24.5,-24.0,-23.5,-23.0,-22.5,-22.0,-21.5,-21.0,-20.5,-20.0,-19.5,-19.0,-18.5,-18.0,-17.5,-17.0,-16.5,-16.0,-15.5,-15.0,-14.5,-14.0,-13.5,-13.0,-12.5,-12.0,-11.5,-11.0,-10.5,-10.0,-9.5,-9.0,-8.5,-8.0,-7.5,-7.0,-6.5,-6.0,-5.5,-5.0,-4.5,-4.0,-3.5,-3.0,-2.5,-2.0,-1.5,-1.0,-0.5,0.0,0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0,5.5,6.0,6.5,7.0,7.5,8.0,8.5,9.0,9.5,10.0,10.5,11.0,11.5,12.0,12.5,13.0,13.5,14.0,14.5,15.0,15.5,16.0,16.5,17.0,17.5,18.0,18.5,19.0,19.5,20.0,20.5,21.0,21.5,22.0,22.5,23.0,23.5,24.0,24.5,25.0,25.5,26.0,26.5,27.0,27.5,28.0,28.5,29.0,29.5,30.0,30.5,31.0,31.5,32.0,32.5,33.0,33.5,34.0,34.5,35.0,35.5,36.0,36.5,37.0,37.5,38.0,38.5,39.0,39.5,40.0)}
D_f68={(0.25,0.25,0.25,0.25)}
beta_opp={(0.0,3.0,3.0,3.0)}
W_opp={
  (0.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (1.0,0.0,0.0,0.0,0.0,0.0,0.0),
  (1.0,1.0,1.0,1.0,1.0,0.0,0.0),
  (1.0,1.0,1.0,1.0,1.0,1.0,1.0)
}
W_eval={(1.0,1.0,1.0,1.0,1.0,1.0,1.0)}
k_eval={(0.6)}
draw_band={(0.5)}
gamma={(16.0)}

## Equations
s' = oracle(s, u)   (deterministic rules; refuses illegal u)
P(o_m68 = r | s, k) = softmax_r(beta_opp[k] * sign(mover) * W_opp[k] . features(s . r))
q(k) <- q(k) P(o_m68 = r | s, k) / Z   after each opponent move
P(s_f69 | s_H) = (sigma(-k_eval (e + draw_band)), 1 - win - loss, sigma(k_eval (e - draw_band))),  e = sign(agent) W_eval . features(s_H)
G(u) = E_Q[-ln sigma(C_m69)] + E_Q[-ln sigma(C_m70)] - I(s_f68; o_m68 | u) + E_r[sum_u' Q(u') G(u')]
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
s_f29=HiddenState
s_f30=HiddenState
s_f31=HiddenState
s_f32=HiddenState
s_f33=HiddenState
s_f34=HiddenState
s_f35=HiddenState
s_f36=HiddenState
s_f37=HiddenState
s_f38=HiddenState
s_f39=HiddenState
s_f40=HiddenState
s_f41=HiddenState
s_f42=HiddenState
s_f43=HiddenState
s_f44=HiddenState
s_f45=HiddenState
s_f46=HiddenState
s_f47=HiddenState
s_f48=HiddenState
s_f49=HiddenState
s_f50=HiddenState
s_f51=HiddenState
s_f52=HiddenState
s_f53=HiddenState
s_f54=HiddenState
s_f55=HiddenState
s_f56=HiddenState
s_f57=HiddenState
s_f58=HiddenState
s_f59=HiddenState
s_f60=HiddenState
s_f61=HiddenState
s_f62=HiddenState
s_f63=HiddenState
s_f64=HiddenState
s_f65=HiddenState
s_f66=HiddenState
s_f67=HiddenState
s_f68=HiddenState
s_f69=HiddenState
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
o_m30=Observation
o_m31=Observation
o_m32=Observation
o_m33=Observation
o_m34=Observation
o_m35=Observation
o_m36=Observation
o_m37=Observation
o_m38=Observation
o_m39=Observation
o_m40=Observation
o_m41=Observation
o_m42=Observation
o_m43=Observation
o_m44=Observation
o_m45=Observation
o_m46=Observation
o_m47=Observation
o_m48=Observation
o_m49=Observation
o_m50=Observation
o_m51=Observation
o_m52=Observation
o_m53=Observation
o_m54=Observation
o_m55=Observation
o_m56=Observation
o_m57=Observation
o_m58=Observation
o_m59=Observation
o_m60=Observation
o_m61=Observation
o_m62=Observation
o_m63=Observation
o_m64=Observation
o_m65=Observation
o_m66=Observation
o_m67=Observation
o_m68=Observation
o_m69=Observation
o_m70=Observation
u_c0=Action
A_sq=LikelihoodMatrix
A_m64=LikelihoodMatrix
A_m65=LikelihoodMatrix
A_m66=LikelihoodMatrix
A_m67=LikelihoodMatrix
A_m68=LikelihoodMatrix
A_m69=LikelihoodMatrix
A_m70=LikelihoodMatrix
B_board=TransitionMatrix
B_f68=TransitionMatrix
B_f69=TransitionMatrix
C_m69=LogPreferenceVector
C_m70=LogPreferenceVector
D_f68=Prior
E=Habit
beta_opp=Precision
gamma=Precision
pi=PolicyVector
G=ExpectedFreeEnergy
t=Time

## ModelParameters
b_tensor_order: next_state_previous_state_action
num_factors: 70
num_modalities: 71
horizon_plies: 2
beam_width: 4
reply_beam: 4
candidate_limit: 0
candidate_generator: uniform_legal
search: sophisticated_beam
action_selection: map
state_information_gain: excluded
perception_noise: 0.1

## ChessBinding
chess:family=M10
chess:variant=standard
chess:rules_oracle=gnn_chess.oracle
chess:rules_oracle_hash=sha256:1dec2f5622409677de8f98fcd59196ebdafaaa41b9eb77590c18825bae5ca742
chess:tier=T-C
chess:encoding=square_factor
chess:squares=a1,b1,c1,d1,e1,f1,g1,h1,a2,b2,c2,d2,e2,f2,g2,h2,a3,b3,c3,d3,e3,f3,g3,h3,a4,b4,c4,d4,e4,f4,g4,h4,a5,b5,c5,d5,e5,f5,g5,h5,a6,b6,c6,d6,e6,f6,g6,h6,a7,b7,c7,d7,e7,f7,g7,h7,a8,b8,c8,d8,e8,f8,g8,h8
chess:square_values=empty,wP,wN,wB,wR,wQ,wK,bP,bN,bB,bR,bQ,bK
chess:castling_encoding=bitmask(K=1,Q=2,k=4,q=8)
chess:en_passant_values=none,a,b,c,d,e,f,g,h
chess:clock_encoding=halfmove_div_10_cap_10
chess:history_policy=oracle_adjudicated
chess:action_encoding=legal_list_sorted_uci
chess:dynamic_dimensions=num_legal_moves
chess:legality=hard_prior
chess:transition=oracle(deterministic_rules,pure,illegal_action=refuse)
chess:perft=20,400,8902,197281
chess:features=material,piece_square,mobility,king_safety,pawn_structure,threats,mop_up
chess:opponent_types=uniform,materialist,positional,tactician
chess:opponent_likelihood=boltzmann(beta_opp,W_opp)
chess:outcome_model=logistic(W_eval,k_eval,draw_band)
chess:eval_readout=linear_interpolation(eval_bins)
chess:outcomes=loss,draw,win
chess:theory_of_mind_depth=0
chess:focal_color=either
chess:base_model=full_board_m5
chess:perception=synthetic_camera(noise=0.1)
chess:reply_inference=exact_posterior_over_legal_replies

## Footer
ChessPerceptualBoardPOMDP

## Signature
Generated by scripts/generate_models.py (gnn_chess.generate.perception)
