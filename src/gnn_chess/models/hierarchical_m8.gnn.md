# GNN model: hierarchical strategic planning (M8)

## GNNSection
ChessHierarchicalPlanM8

## GNNVersionAndFlags
GNN v1.1

## ModelName
Hierarchical chess model: strategic plans over the full-board planner

## ModelAnnotation
Hierarchical strategic/tactical model (family M8). Level 3: hidden s_f0 is the
strategic situation (initiative, balanced, winning, pressure) and s_f1 is the plan in effect
(attack, consolidate, convert, defend); the control u_c1 selects a plan, which takes effect with
probability plan_commitment per window (the persistence transition B_f1). Level 2
supplies three deterministic abstract observations of the board from the agent's
side: game phase, material balance and own-king danger (gnn_chess.aif.hierarchy,
thresholds in ChessBinding). Level 1 is the full-board model full_board_m5: its
W_eval becomes the plan-belief-weighted row mixture q(s_f1) . W_plan, so the plan
sets the lower level's evaluation preferences top-down. The level-3 belief and
plan update every plan_update_plies agent moves, and immediately after a capture
or a check. A, B, C, D and W_plan are declared modelling assumptions, not fitted
values.

## StateSpaceBlock
pi[4,type=float]   # policy vector: one entry per candidate action
s_f0[4,1,type=int]     # strategic situation
s_f1[4,1,type=int]     # plan in effect
o_m0[3,1,type=int]     # phase bin
o_m1[3,1,type=int]     # material balance bin (agent side)
o_m2[3,1,type=int]     # own-king danger bin
u_c1[4,1,type=int]     # plan selection
A_m0[3,4,type=float]
A_m1[3,4,type=float]
A_m2[3,4,type=float]
B_f0[4,4,4,type=float]
B_f1[4,4,4,type=float]
C_m0[3,type=float]
C_m1[3,type=float]
C_m2[3,type=float]
D_f0[4,type=float]
D_f1[4,type=float]
E[4,type=float]
W_plan[4,7,type=float]
plan_commitment[1,type=float]
gamma_plan[1,type=float]
G[pi,type=float]
t[1,type=int]

## Connections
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
t-s_f0

## InitialParameterization
A_m0={
  (0.35,0.4,0.1,0.3),
  (0.5,0.4,0.4,0.5),
  (0.15,0.2,0.5,0.2)
}
A_m1={
  (0.15,0.15,0.05,0.5),
  (0.6,0.7,0.2,0.4),
  (0.25,0.15,0.75,0.1)
}
A_m2={
  (0.6,0.5,0.6,0.15),
  (0.3,0.35,0.3,0.35),
  (0.1,0.15,0.1,0.5)
}
B_f0={
  ((0.45,0.5,0.3,0.2),(0.3,0.15,0.05,0.05),(0.1,0.05,0.02,0.05),(0.1,0.05,0.05,0.1)),
  ((0.1,0.4,0.5,0.7),(0.45,0.8,0.85,0.9),(0.05,0.1,0.03,0.15),(0.15,0.4,0.15,0.6)),
  ((0.35,0.05,0.15,0.05),(0.05,0.02,0.03,0.02),(0.75,0.8,0.93,0.75),(0.0,0.0,0.0,0.0)),
  ((0.1,0.05,0.05,0.05),(0.2,0.03,0.07,0.03),(0.1,0.05,0.02,0.05),(0.75,0.55,0.8,0.3))
}
B_f1={
  ((1.0,0.30000000000000004,0.30000000000000004,0.30000000000000004),(0.7,0.0,0.0,0.0),(0.7,0.0,0.0,0.0),(0.7,0.0,0.0,0.0)),
  ((0.0,0.7,0.0,0.0),(0.30000000000000004,1.0,0.30000000000000004,0.30000000000000004),(0.0,0.7,0.0,0.0),(0.0,0.7,0.0,0.0)),
  ((0.0,0.0,0.7,0.0),(0.0,0.0,0.7,0.0),(0.30000000000000004,0.30000000000000004,1.0,0.30000000000000004),(0.0,0.0,0.7,0.0)),
  ((0.0,0.0,0.0,0.7),(0.0,0.0,0.0,0.7),(0.0,0.0,0.0,0.7),(0.30000000000000004,0.30000000000000004,0.30000000000000004,1.0))
}
C_m0={(0.0,0.0,0.0)}
C_m1={(-2.0,0.0,2.0)}
C_m2={(0.0,-0.5,-2.0)}
D_f0={(0.2,0.6,0.1,0.1)}
D_f1={(0.25,0.25,0.25,0.25)}
E={(0.25,0.25,0.25,0.25)}
W_plan={
  (1.0,1.0,1.5,1.5,0.75,1.5,1.0),
  (1.0,1.0,0.75,1.5,1.5,1.0,1.0),
  (1.25,0.75,1.0,1.0,1.0,1.0,2.0),
  (1.0,1.0,0.75,2.0,1.25,1.5,0.5)
}
plan_commitment={(0.7)}
gamma_plan={(4.0)}

## Equations
q(s_f1') = B_f1[:, :, u] q(s_f1)
q(s_f0') = sum_p q(s_f1' = p) B_f0[:, :, p] q(s_f0)
q(s_f0 | o) is proportional to q(s_f0') prod_m A_m[o_m, :]
G(u) = sum_m KL(A_m q(s_f0'|u) || sigma(C_m)) + E_q(s_f0'|u)[H(A_m)]
u* = argmax sigma(ln E - gamma_plan G(u));  level-1 W_eval = q(s_f1) . W_plan

## Time
Dynamic
DiscreteTime=t
ModelTimeHorizon=1

## ActInfOntologyAnnotation
s_f0=HiddenState
s_f1=HiddenState
o_m0=Observation
o_m1=Observation
o_m2=Observation
u_c1=Action
A_m0=LikelihoodMatrix
A_m1=LikelihoodMatrix
A_m2=LikelihoodMatrix
B_f0=TransitionMatrix
B_f1=TransitionMatrix
C_m0=LogPreferenceVector
C_m1=LogPreferenceVector
C_m2=LogPreferenceVector
D_f0=Prior
D_f1=Prior
E=Habit
gamma_plan=Precision
pi=PolicyVector
G=ExpectedFreeEnergy
t=Time

## ModelParameters
b_tensor_order: next_state_previous_state_action
num_factors: 2
plan_update_plies: 4
plan_update_events: capture,check
level1_model: full_board_m5

## ChessBinding
chess:family=M8
chess:variant=standard
chess:tier=T-A
chess:object_model=full_board_m5
chess:situations=initiative,balanced,winning,pressure
chess:plans=attack,consolidate,convert,defend
chess:phase_values=opening,middlegame,endgame
chess:material_values=behind,level,ahead
chess:danger_values=low,medium,high
chess:features=material,piece_square,mobility,king_safety,pawn_structure,threats,mop_up
chess:phase_endgame_below=0.35
chess:phase_opening_fullmoves=12
chess:material_margin=1.5
chess:danger_edges=2,4

## Footer
ChessHierarchicalPlanM8

## Signature
Generated by scripts/generate_models.py (gnn_chess.generate.cognition)
