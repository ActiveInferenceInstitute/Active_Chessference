# GNN Example: Chess Strategic 3-State POMDP

## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Chess Strategic Regime POMDP

## ModelAnnotation
Hidden states: 0=worse, 1=equal, 2=better (regime of the position from the agent's side).
Observations: 0=eval bin negative, 1=eval bin near zero, 2=eval bin positive (noisy engine/heuristic readout).
Actions: 0=consolidate (low variance), 1=maintain, 2=attack (high variance).
The agent prefers positive evaluation observations. Illustrative parameters; not fitted.
This is the hand-authored exemplar of SPEC.md Appendix A, reproduced with its
action-major B layout (b_tensor_order: action_next_state_previous_state).

## StateSpaceBlock
A[3,3,type=float]
B[3,3,3,type=float]
C[3,type=float]
D[3,type=float]
E[3,type=float]
s[3,1,type=float]
s_prime[3,1,type=float]
o[3,1,type=int]
π[3,type=float]
u[1,type=int]
G[π,type=float]
t[1,type=int]

## Connections
D>s
s-A
A-o
s>s_prime
s-B
C>G
E>π
G>π
π>u
B>u
u>s_prime

## InitialParameterization
A={
  (0.7, 0.2, 0.1),
  (0.2, 0.6, 0.2),
  (0.1, 0.2, 0.7)
}

B={
  ( (0.7, 0.1, 0.0), (0.3, 0.8, 0.3), (0.0, 0.1, 0.7) ),
  ( (0.8, 0.15, 0.0), (0.2, 0.7, 0.2), (0.0, 0.15, 0.8) ),
  ( (0.6, 0.3, 0.1), (0.1, 0.3, 0.2), (0.3, 0.4, 0.7) )
}

C={(-2.0, 0.0, 2.0)}

D={(0.2, 0.6, 0.2)}

E={(0.3333, 0.3333, 0.3334)}

## Equations
# qs = infer_states(observation)
# G(pi) = EFE(pi)
# u ~ softmax(-G)

## Time
Time=t
Dynamic
Discrete
ModelTimeHorizon=Unbounded

## ActInfOntologyAnnotation
A=LikelihoodMatrix
B=TransitionMatrix
C=LogPreferenceVector
D=PriorOverHiddenStates
E=Habit
G=ExpectedFreeEnergy
s=HiddenState
s_prime=NextHiddenState
o=Observation
π=PolicyVector
u=Action
t=Time

## ModelParameters
b_tensor_order: action_next_state_previous_state
num_hidden_states: 3
num_obs: 3
num_actions: 3
num_timesteps: 40

## ChessBinding
chess:family=strategic_exemplar
chess:variant=abstract
chess:tier=T-A
chess:encoding=abstract
chess:states=worse,equal,better
chess:observations=eval_negative,eval_near_zero,eval_positive
chess:actions=consolidate,maintain,attack

## Footer
Chess Strategic Regime POMDP v1 - GNN_Chess illustrative exemplar.

## Signature
Hand-authored exemplar (SPEC.md Appendix A); not generated.
