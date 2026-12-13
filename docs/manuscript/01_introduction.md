# What chess tests about active inference under uncertainty {#sec:introduction}

## Inspectable decisions and comparable play {#sec:intro-question}

Chess has been a benchmark for machine reasoning since @shannon1950programming
estimated its game tree. Strong programs search and learn
[@campbell2002deepblue; @silver2018alphazero]. Strength against such programs
sets the historical context for a different question. Can we specify an agent
whose rules, beliefs about its opponent, preferences, and search decisions can
be inspected together? And within a common comparison pool, how do changes to
that specification affect its choices, computational cost, and rated play?

## Rule state, opponent uncertainty, and computation {#sec:intro-uncertainty}

The rules of orthodox chess define a deterministic game between two players.
Given the rule state and a legal move, the next state is determined. Fix a
Markov opponent policy and look only at the decision points of one player,
and a single-agent Markov decision problem results. A stationary opponent
type that the player must infer adds a hidden variable. A noisy observation
of the board, or the unseen king in Kriegspiel, changes what the player can
observe. These are distinct ways to obtain a partially observed problem
[@shapley1953stochastic; @kaelbling1998pomdp].

An observed board can also be hard to evaluate. A planner with a restricted
horizon may be uncertain about the consequences of a move because it has
limited time and features. That computational limitation motivates the
search-control model. The hidden opponent type, the observed board, and the
planner's uncertainty about the value of searching further therefore occupy
different roles in this family of models.

## A family of declared models {#sec:intro-family}

Every model is a Generalized Notation Notation (GNN) document
[@smekal2023gnn; @gnn2026repo], parsed by the pinned reference parser and
checked against the code that runs it. The families range from Hexapawn, whose
tensors are fully enumerated, through tablebase-verified endgames, to full
chess. Full chess has about $4.8 \times 10^{44}$ legal positions
[@tromp2022positions], far too many for a dense transition tensor, so its
transitions are delegated to a declared, digest-pinned rules oracle.

## Model and experimental contributions {#sec:intro-contributions}

The contributions are:

1. **A specification.** Chess and its variants expressed as GNN generative
   models with explicit representation tiers (inline tensors, hashed sidecars,
   oracle-defined transitions), checked by the upstream GNN importer and by
   cross-boundary conformance tests (@sec:gnn).
2. **Verified exact models.** Hexapawn and the KQK, KRK and KPK endgames, whose
   agents are checked against solved game values (@sec:exact).
3. **A full-board agent.** It infers its opponent's type by Bayes' rule and
   selects moves by expected free energy, reporting the decomposition of every
   move (@sec:fullboard). It is extended with metareasoning, hierarchy and
   theory of mind (@sec:cognition), with hidden-information and perceptual
   variants (@sec:hidden), and with learning and calibration (@sec:learning).
4. **Measured behaviour and two documented failure modes.** Every number is
   bound to a recorded run (@sec:results). The failure modes concern
   Kullback-Leibler risk in a win/draw/loss outcome space, and they motivate
   the objective the full-board model declares (@sec:fullboard-objective).
5. **Cost and rated play.** Exact counts where representations can be
   enumerated, measured feature evaluations for selected planning
   configurations, and separate heuristic cost estimates (@sec:complexity).
   Closed-pool ratings and bootstrap contrasts quantify how these agents'
   performance changes across the tested settings (@sec:ratings;
   @sec:dimensions).

The measurements answer three questions at different levels. Differential
rule checks and solved small games test implementation correctness. Synthetic
opponents and paired comparisons show what the declared beliefs and objectives
do under controlled conditions. Ratings summarize scores in a fixed pool of
these agents, typed opponents, and simple baselines. Human move prediction and
the strength of established chess engines provide context from other studies.

## Organisation of the study {#sec:intro-organisation}

The opening figures connect chess as a family of GNN documents
(@fig:ga-models) to the full-board agent's choice of move (@fig:ga-agent).
The next pair separates the evidence for learning an opponent's type
(@fig:ga-probing) from the comparison of search cost and playing strength
(@fig:ga-strength).

The paper moves from specification to behaviour to cost and strength. The
background in @sec:background introduces active inference, opponent models
and the computer-chess literature the models draw on. The specification
language and its conformance checks are described in @sec:gnn, and the rules
oracle that defines full-board transitions in @sec:oracle. The model families
then introduce exact small games and endgames
(@sec:exact), the full-board agent (@sec:fullboard), hidden information
(@sec:hidden), cognition (@sec:cognition) and learning (@sec:learning).
Computational cost is accounted in @sec:complexity, strength and its scaling
with compute in @sec:ratings, and its dependence on each model dimension in
@sec:dimensions. An evidence map (@sec:results), a discussion
(@sec:discussion), the reproducibility record (@sec:reproducibility) and the
conclusion close the paper. Three supplements catalogue the packaged models
(@sec:supp-models), record each experiment's provenance
(@sec:supp-provenance) and inventory each declared tensor with a heatmap,
sidecar summary, or declaration listing (@sec:supp-matrices).
