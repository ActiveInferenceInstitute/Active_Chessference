```{=html}
<div id="paper-frontmatter" class="paper-frontmatter">
```

```{=html}
<div id="paper-frontmatter-1" class="paper-frontmatter-page">
```

```{=latex}
% template-paper-frontmatter-begin:1
```

# Graphical abstract I: from chess rules to executable generative models {.unnumbered .unlisted}

![How chess rules become executable generative models. (a) Deterministic generation, pinned parsing, and family-specific conformance checks link each GNN document to its agent. (b) Model cards identify what each family hides and compare the sizes of their joint hidden-state spaces on a shared logarithmic scale. (c) Hexapawn stores its transitions inline, the digest-pinned KRK sidecar supplies moves-to-mate values, and a digest-pinned oracle computes full-board transitions on demand.](../figures/ga_models.png){#fig:ga-models}

```{=latex}
% template-paper-frontmatter-end:1
```

```{=html}
</div>
```


```{=html}
<div id="paper-frontmatter-2" class="paper-frontmatter-page">
```

```{=latex}
% template-paper-frontmatter-begin:2
```

# Graphical abstract II: from legal moves to planning and opponent inference {.unnumbered .unlisted}

![How the full-board agent scores moves and updates beliefs. (a) Predicted replies weight outcome and evaluation costs. Information about the opponent lowers the score $G$. The policy is proportional to $\exp(-\gamma G)$ under the uniform move prior. (b) The three-ply trace follows Qe5 through two retained replies, updates the type belief within each branch, and scores the continuations. At this depth Qg5 ranks first. (c) The declared two-ply agent selects Qe5. The cover gives the score difference between the runner-up and Qe5, in nats. The bars decompose the leading scores relative to Qe5 and show its forecast under the current type belief. (d) One seeded game's type posterior sits above the separate E5 identification counts.](../figures/ga_agent.png){#fig:ga-agent}

```{=latex}
% template-paper-frontmatter-end:2
```

```{=html}
</div>
```


```{=html}
<div id="paper-frontmatter-3" class="paper-frontmatter-page">
```

```{=latex}
% template-paper-frontmatter-begin:3
```

# Graphical abstract III — Identifying a simulated opponent {.unnumbered .unlisted}

![Identifiability and the value of probing (E17). (a) As the typed policies converge, mean pairwise Jensen–Shannon divergence between reply distributions falls on a fixed set of positions. (b) Dots compare the posterior mass on the true type with and without a strong information gain term. The paired games share opening, color, type and seed within each shrinkage level. Only the unshrunk case has an interval wholly above zero.](../figures/ga_probing.png){#fig:ga-probing}

```{=latex}
% template-paper-frontmatter-end:3
```

```{=html}
</div>
```


```{=html}
<div id="paper-frontmatter-4" class="paper-frontmatter-page">
```

```{=latex}
% template-paper-frontmatter-begin:4
```

# Graphical abstract IV — Search effort and playing strength {.unnumbered .unlisted}

![Rated play against search effort (E13 and E14). Panel (a) gives internal Elo against feature evaluations per move for the depth family and the depth-by-width grid, alongside measured search effort. Panel (b) compares the best-minus-worst internal Elo over the values tested for each dimension, with bootstrap intervals. Panel (c) shows the frontier of rated configurations by point estimate and feature-call cost. The random mover is the rating anchor. The frontier describes the sampled configurations and their fixed opponents.](../figures/ga_strength.png){#fig:ga-strength}

```{=latex}
% template-paper-frontmatter-end:4
```

```{=html}
</div>
```

```{=html}
</div>
<div id="paper-body" class="paper-body">
```

```{=latex}
% template-paper-frontmatter-body
```

# Abstract {.unnumbered}

Orthodox chess is a deterministic, perfect-information game. A player can
observe the board and still face uncertainty about an opponent's policy, or
have too little computation to evaluate the consequences of a move. We
express these problems as a family of generative models in Generalized
Notation Notation (GNN), from Hexapawn and tablebase endgames to full chess,
Kriegspiel, and noisy perception. A pinned parser checks the declarations, and
family tests link them to the code that runs them. A digest-pinned rules oracle
computes full-board transitions on demand.

The full-board agent updates a posterior over opponent types and records how
expected costs, information about the type, and search continuations contribute
to its choices. An objective ablation documents two failure modes of
Kullback–Leibler risk for the declared win/draw/loss forecast. Exact planners
recover the solved Hexapawn outcome and match tablebase-optimal mating play
under the studied endgame conditions. In the restricted Kriegspiel rook
endgame, including information gain increases the number of mates against
the seeded uniform defender.

In the closed rating pool, the second ply gained 298
internal Elo along the tested depth sequence. Later depth steps yielded smaller
estimated gains, and a policy that selectively buys deeper search achieved a
high fitted rating with fewer feature evaluations than always searching to
three plies. The depth sweep spanned 376 internal Elo.
In the crossed design, planning depth explained
99% of the between-cell variance for epistemic
weight, and the interaction contrasts were inconclusive. In matched
synthetic games, the strongest epistemic weight produced its largest
true-type posterior gain at the declared types. Its fitted gain declined as
the types converged. Score contrasts remained inconclusive near the scoring
ceiling. These results characterize the declared agents, their tested
opponents, and the recorded opening schedule.

**Suggested citation.** Friedman, D. A. (2026). *Chess as Generative Models:
Active Inference Agents Specified in Generalized Notation Notation, from
Hexapawn to Full Chess* (Preprint v1). Zenodo.
<https://doi.org/10.5281/zenodo.24837996>

GitHub repository: <https://github.com/ActiveInferenceInstitute/Active_Chessference>



---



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



---



# Decision models for imperfect knowledge and selective search {#sec:background}

## Active inference on discrete state spaces {#sec:bg-aif}

A discrete active inference agent [@friston2017process; @dacosta2020synthesis;
@parr2022active] holds a generative
model with likelihoods $\mathbf{A}$ (observations given hidden states),
transitions $\mathbf{B}$ (next state given state and control), log preferences
$\mathbf{C}$ over observations, an initial prior $\mathbf{D}$ and a habit
$\mathbf{E}$ over controls. Policies are scored by the expected free energy

$$
G(\pi) = \sum_\tau \Big[ \underbrace{D_{\mathrm{KL}}\big[Q(o_\tau \mid \pi)\,\Vert\,\sigma(\mathbf{C})\big]}_{\text{risk}}
+ \underbrace{\mathbb{E}_{Q(s_\tau \mid \pi)} \mathrm{H}\big[P(o_\tau \mid s_\tau)\big]}_{\text{ambiguity}}
- \underbrace{\mathbb{E}_{Q(o_\tau \mid \pi)} D_{\mathrm{KL}}\big[Q(\theta \mid o_\tau, \pi)\,\Vert\,Q(\theta \mid \pi)\big]}_{\text{parameter information gain}} \Big]
$$ {#eq:efe}

and policies are assigned probabilities $Q(\pi) = \sigma(\ln \mathbf{E} - \gamma G)$.
Here $\sigma$ is the softmax. Sophisticated
inference [@friston2021sophisticated] evaluates this recursively over future
beliefs, so each future action is conditioned on the observations that precede
it. The risk term equals the expected negative log preference minus the
entropy of the predicted observations. With the same observation modality in
both the risk and ambiguity terms, their sum is expected preference cost minus
the mutual information between that observation and its hidden state. The
parameter term instead measures how the observation informs an unknown model
quantity [@schwartenbeck2019curiosity]. A planner can therefore represent both
what it may learn about the state and what it may learn about how that state
generates data. The distinction depends on the joint distribution used for
each calculation. In chess, the entropy of a leaf's predicted game outcome
and the entropy of a square-observation channel describe different quantities.

@millidge2021whence review derivations and interpretations of the expected
free energy. The agents here implement their declared recursion in NumPy.
This is one computational route alongside the discrete implementation in
pymdp [@heins2022pymdp] and factor-graph approaches such as reactive message
passing for constrained Bethe free energy [@bagaev2023reactive]. The executable
GNN declarations identify the model and its binding requirements.

| Symbol | Meaning in the full-board model |
|---|---|
| $x,u,r$ | Rule state, agent move, and opponent reply |
| $K,k,q_k$ | Opponent type, a possible type, and its posterior probability |
| $L_k,m_q$ | Type-conditioned reply likelihood and its posterior mixture |
| $I_q(K;R\mid x,u)$ | Expected information about the type in the reply to $u$, in nats |
| $h,B,R_b$ | Remaining search plies, own-move beam width, and reply-beam width |
| $\beta_k,\gamma,\omega,\lambda$ | Type-specific precision, own-choice precision, weight on type information, and slope of the evaluation preference |
| $R_i,N$ | Internal rating of player $i$ and feature evaluations per move |

: Notation for the decision model, search approximation, and ratings. {#tbl:notation}

The symbols in @tbl:notation keep the opponent's reply model, the agent's
own search, and the rating model separate.

## Planning as inference over actions and observations {#sec:bg-planning}

Treating action selection as inference predates active inference. In
control as inference, an auxiliary likelihood of "optimality", whose
logarithm is the reward, turns planning into posterior inference over
actions or trajectories [@botvinick2012planning; @levine2018reinforcement].
For a class of stochastic control problems whose control cost is a
Kullback–Leibler divergence, finding the optimal action becomes a linear
problem [@todorov2009efficient], and approximate inference on a graphical
model can compute it [@kappen2012optimal]. Active inference differs mainly
in where value enters the generative model: as prior preferences over
outcomes rather than as an optimality variable [@millidge2020relationship].
The objective the full-board model declares (@sec:fullboard-objective)
combines expected preference cost and information about the opponent.
Information-directed exploration also appears in Bayesian decision methods.
For example, @russo2018information select actions using a tradeoff between
expected regret and information about an optimal action. Here information
concerns a declared opponent type, and the code subtracts it from a
preference cost with a declared weight. The learned quantity and the decision
rule differ between the two formulations.

Exact sophisticated inference recurses backwards over beliefs, and its
cost grows exponentially with the horizon. When preferences encode reward,
the standard active inference scheme on partially observed Markov decision
processes can produce Bellman-optimal actions only one step ahead.
Sophisticated inference can do so on any finite horizon
[@dacosta2023reward]. The exact agents of @sec:exact, which recurse over
fully observed states, reach solved values in this way, and the endgame
agents show how much that depends on a correct model of the defender
(@sec:endgames).
Tractable variants bound the search instead. One samples policies by Monte
Carlo tree search [@fountas2020deep]. Another grows a tree by expansion, and
there forward and backward propagation of the expected free energy
correspond to standard and sophisticated inference [@champion2022branching].
The full-board planner is a third, deterministic bound: it expands the first
two plies exhaustively and truncates later plies to beams
(@sec:fullboard-planning). Other planning objectives divide the epistemic
and pragmatic terms differently, among them a generalised free energy in
which preferences over outcomes are part of the generative model
[@parr2019generalised] and a constrained Bethe free energy optimised by
message passing [@vandelaar2022active]. Neither is tested here.


## Opponent policies as hypotheses for inference {#sec:bg-opponents}

A Boltzmann-rational opponent of type $k$ chooses reply $a$ among the legal
moves with probability $\propto \exp(\beta_k v_k(a))$, which is Luce's choice
rule [@luce1959choice]. Inferring the type from observed moves is inverse
planning [@baker2009inverse].

Game-tree search has its own tradition of explicit opponents.
Opponent-model search replaces the minimax assumption with a model of the
opponent's evaluation, so that the opponent's limitations can be exploited
[@iida1993potential]. Recursive multi-model search lets that model contain
a model of the searcher in turn [@carmel1998pruning; @albrecht2018autonomous].
The minimax comparison instead backs up a worst-case reply under a
zero-sum objective. Its answer can differ from a backup that averages
replies under a calibrated stochastic policy. A posterior over a declared
set of opponent types is what the agent-modelling literature calls
type-based reasoning [@albrecht2018autonomous]. The closest precedent in
games is Bayesian opponent modelling in poker, which keeps a posterior over
opponent strategies and plays a response to it [@southey2005bayes]. The
full-board model adds one thing: the type is a factor of the generative
model, so the information that replies carry about it enters the objective
that ranks moves.

Treating type as a stationary hidden factor lets the agent score moves by
how informative a reply will be within its hypothesis set. It is the expected
information of an experiment in Lindley's sense [@lindley1956measure;
@mackay1992information]. The sum over replies is exact for the declared
likelihoods. Confidence about a declared type is meaningful only relative to
that likelihood family, especially when the data come from opponents outside
it (@sec:ratings-dimensions). @mcilroyyoung2020maia study human move prediction
in chess and distinguish it from choosing strong moves. The synthetic
opponent experiments here test identification under explicit generating
assumptions.

## Search depth, branching, and selectivity {#sec:bg-search}

Game-tree and state-space estimates [@shannon1950programming;
@allis1994searching; @tromp2022positions] fix what can be enumerated.
Shannon also distinguished full-width search from selective search that
follows only plausible lines [@shannon1950programming]. The beams of the
full-board planner are selective in this sense. Deeper search is not
guaranteed to decide better: on idealised game trees with an imperfect
evaluation, searching deeper can make minimax decisions worse
[@nau1982investigation]. The value of depth is therefore an empirical
question for each evaluator, and @sec:ratings measures it for this one.

## Solved endgames and small variants {#sec:bg-solved}

Retrograde analysis [@thompson1986retrograde] solves endgames exactly; we use
it to verify agents on KQK, KRK and KPK. Hexapawn [@gardner1962hexapawn] is a
3×3 pawn game that is a second-player win, and Gardner's 5×5 minichess has
been weakly solved as a draw [@mhalla2013gardner].

## Chess with hidden boards and restricted observations {#sec:bg-hidden}

Kriegspiel hides the opponent's pieces behind a referee. Its KR vs K ending
has been programmed [@bolognesi2003kriegspiel], and Monte Carlo tree search
has been applied to the full game [@ciancarini2009kriegspiel].

## Bounded rationality and metareasoning {#sec:bg-bounded}

Choosing *how much* to compute is itself a decision [@russell1991right],
analysed as resource-rational behaviour by @lieder2020resource. The
metareasoning model (@sec:cognition) makes deeper search a control whose value
is information gain about the best move. The choice of which computation to run has been formalised as a Bayesian selection problem. Its approximations outperform bandit-based heuristics for Monte Carlo tree search in Go [@hay2012selecting]. Human planners adapt how much and how they plan in a way broadly consistent with optimal resource-constrained strategies [@callaway2022rational]. Hierarchical, temporally nested
models [@friston2017deep] let slow strategic beliefs set preferences for fast
tactical choices.



---



# From GNN declarations to executable chess models {#sec:gnn}

## GNN documents, parser pin, and conformance checks {#documents-pin-and-conformance}

Every model is a GNN Markdown document with the standard sections
(`StateSpaceBlock`, `Connections`, `InitialParameterization`, `Equations`,
`Time`, `ActInfOntologyAnnotation`, `ModelParameters`) and one extension
section, `ChessBinding`, made of `chess:key=value` lines. The pinned parser
(GNN v6.0.0, commit `574a43ed`) passes the extension section through
unchanged. Every symbolic dimension is declared with its concrete
type-checking bound, so the pinned type checker reports no findings. The
repository consumes GNN in the way the GNN downstream-adoption guide
prescribes. A pin file names the release, the commit, the specification
files and the SHA-256 of seven parser files. A pointer file names the pin, the
revision and the conformance job. The upstream importer reader
(`python -m gnn.importers check --require-pointer`) validates all three. At run
time an agent refuses to load a model unless the installed parser's version
and file digests match the pin and the model's bytes match the package
manifest.

Conformance connects syntax, provenance, and selected executable
properties. The parser first produces the model representation used by
the binder. Digests then identify the parser files, declaration, sidecars,
and oracle implementation under review. Executable family checks test
the stated properties of that bound artifact. Generated
documents must be byte-identical to their generator's current output. Each
model family registers a check that binds the parsed document and compares
it, field by field, with the implementation. Inline tensors are compared with
tensors re-derived from the rules. Declared factor cardinalities are compared
with the encoder, declared features with the feature functions, and the
recorded oracle digest with the installed rules sources. The packaged
inventory is 14 models, all of which conform (@tbl:inventory).

## Representation tiers for tensors and transitions {#representation-tiers}

The specification distinguishes four ways a tensor can exist:

- **T-A, inline.** Every number is in the document (Hexapawn; the strategic
  exemplar).
- **T-B, sidecar.** Arrays live in a hashed file beside the document, and the
  document records the file's digest (the endgame tablebases).
- **T-C, oracle.** A declared, digest-pinned function computes a transition or
  likelihood on demand (the full-board transition `B_board`, the opponent-reply
  likelihood over the legal list).
- **T-D, approximate belief.** A belief is represented by factored marginals or
  particles. The Kriegspiel model needs none of this, because its hidden factor
  is small enough to keep an exact belief.

A backend declares the representation tiers it can evaluate. An unsupported
tier is an explicit conformance failure. A bounded planner may still restrict
which legal moves it searches at runtime, according to its declared
beam rule.

The tiers separate the specification from any one inference engine, and
engines need different things. A dense-tensor library such as pymdp
[@heins2022pymdp] works from tensors held in memory, which only tier T-A
supplies as written. A message-passing engine works from the model's
factorisation and local constraints [@bagaev2023reactive], which the
`Connections` section declares. Every engine needs the oracle for tier T-C.
Declaring the tier turns these requirements from conventions into
something a backend can check.

## The full-board declaration and its factors {#the-full-board-declaration}

The full-board document declares 70 hidden factors:

- 64 squares with 13 values each (empty, then white and black pawn, knight,
  bishop, rook, queen, king);
- side to move, a 16-value castling-rights bitmask, a 9-value en passant file,
  and an 11-bin halfmove clock;
- the opponent's type;
- the game's eventual outcome from the agent's side.

All 64 squares are observed through one tied likelihood `A_sq`. Declared as
the identity it makes the board fully observed; replaced by a confusion matrix
it becomes the perceptual model (@sec:hidden). Controls index the dynamic
legal-move list in sorted-UCI order. The symbolic dimension `num_legal_moves`
is declared at its type-checking bound of 218, the largest legal-move count
known for standard chess, and the controls parse it as a named reference.
That is how the declaration expresses the specification's open question about
dynamic action sets. Tree-search formulations of active inference face the same question and answer it procedurally, by expanding only the actions that exist at each node [@champion2022branching]. GNN has no declarative counterpart yet. The document has
500 connections, written out explicitly: tied observations,
the oracle handle's inputs and outputs, the opponent-reply likelihood's
dependence on the board and type, and the outcome's dependence on the board.

| Model | Family | Tier | Hidden factors | Edges |
|---|---|---|---:|---:|
| Hexapawn (black) | M0 | T-A | 1 | 13 |
| KPK endgame | M2 | T-B + T-C | 1 | 13 |
| Full board | M5 + M6 | T-C | 70 | 500 |
| Kriegspiel KR vs K | M9 | T-C | 3 | 38 |
| Perception | M10 | T-C | 70 | 500 |

: Selected packaged models. All 14 packaged models parse under the
pinned GNN parser and pass their family conformance checks; the full inventory
is in Supplement S1 (@sec:supp-models). {#tbl:inventory}

The full-board document, drawn from its parsed declarations, is in
@fig:factor-graph. The graph shows which tensors exist; Supplement S3
(@sec:supp-matrices) inventories their representations using drawn values,
sidecar summaries, and listings for arrays whose values are supplied by an
oracle or position-dependent rule. For the
full board, the identity likelihoods (@fig:matrices-full-board-m5-part1) are
what make the board fully observed, and the opponent-type precisions, weights
and outcome preferences follow in @fig:matrices-full-board-m5-part2. The
perceptual model differs only in its square likelihood, a confusion matrix
whose off-diagonal mass is the noise (@fig:matrices-perception-m10-part1).

![The full-board GNN document as a factor graph, drawn from the parsed declarations rather than by hand. Columns run from parameters and priors through likelihoods and transitions to hidden factors, observations and the policy. The sixty-four tied square factors are grouped into one node; the rules-oracle handle stands in for a dense transition tensor; the opponent-type factor feeds the reply likelihood, and the outcome factor carries the preferences that score plans.](../figures/factor_graph.png){#fig:factor-graph}



---



# Legal moves and verification of the rules oracle {#sec:oracle}

## Rules-oracle interface and game history {#sec:oracle-interface}

A pure function computes legal moves in canonical sorted-UCI order.
`push` returns the successor position. The game layer also retains the
history used for repetition. These operations define the rule state in
the decision model (@sec:supp-formalism-state). The implemented orthodox
termination rules cover checkmate, stalemate, insufficient material, the seventy-five-move rule
and fivefold repetition end the game automatically. The fifty-move rule and
threefold repetition are claimable, and the agents' history policy
(`oracle_adjudicated`) claims them. The oracle also writes FEN under an
explicit en passant convention, SAN with disambiguation following the PGN
standard, and PGN with comments, numeric annotation glyphs and nested
variations.

## Validation against reference counts and python-chess {#sec:oracle-validation}

The oracle is checked against reference counts and an independent
implementation. Perft node counts on six standard
positions match their references at every depth checked (20
position-depth pairs). One reference FEN, recalled incorrectly at first, was
caught because the independent oracle disagreed with the constant, not with
our generator. A differential check uses python-chess as an independent
oracle for legal-move sets, FEN and SAN at every ply of
200 random games (74,843 plies) and finds
0 mismatches. That check found two real defects during
development: an insufficient-material rule for opposite-coloured bishops, and
SAN disambiguation order. Both were fixed before any agent result was recorded.
The checked perft positions and sampled plies bound the scope of this
differential evidence. They complement the family-specific checks on
the smaller enumerated games.



---



# Exact solutions for Hexapawn and chess endgames {#sec:exact}

## Hexapawn and exact backward induction {#sec:hexapawn}

Hexapawn has 135 reachable positions. The model for the agent playing a given
colour has one hidden factor: the positions where that colour is to move, plus
three absorbing outcomes (WIN, LOSS, FORFEIT). Controls are slots in the
sorted legal-move list. The opponent belongs to the environment and moves
uniformly at random, which is a theory of mind of depth zero. A slot beyond the
legal list leads to FORFEIT, so every `B` slice is column-stochastic without
mass repair, and the runtime legality mask never selects such a slot. Every
tensor is derived from the Hexapawn rules and written inline; conformance
re-derives them and requires bit-for-bit equality.

The agent plans by exact backward induction of the sophisticated expected free
energy:

$$
G_\tau(u \mid s) = \sum_m \Big[ D_{\mathrm{KL}}\big[Q(o_m \mid u)\,\Vert\,\sigma(\mathbf{C}_m)\big] + \mathbb{E}_{Q(s' \mid u)} \mathrm{H}[\mathbf{A}_m] \Big]
+ \mathbb{E}_{s' \sim \mathbf{B}(\cdot \mid s, u)} \sum_{u'} Q_{\tau+1}(u' \mid s')\, G_{\tau+1}(u' \mid s')
$$ {#eq:exact}

Because an absorbing WIN accrues its preference at every remaining step, the
agent prefers faster wins. In every state where its colour has a forced win,
the minimum-$G$ move preserves the win under both the uniform- and
perfect-opponent models checked here. This agreement with the solved value
is a check on the declared recursion in this enumerated game. The black
agent wins 500 of
500 games against a perfect White and 500 of
500 against a uniform one. The white agent wins
0 of 500 against a perfect Black, which is
the theoretical value because Hexapawn is a second-player win
[@gardner1962hexapawn]; @fig:hexapawn shows all four match-ups.

The policy behind those results is laid out in @fig:hexapawn-policy, which
gives the expected free energy of every legal-move slot in every state where
Black decides. Dark cells are moves that let the opponent force a loss. Where
several slots share the lowest value they lead to equally fast outcomes under
the model, and the agent takes the first.

![Exact Hexapawn policy for Black (M0): the expected free energy $G$ (nats, shading) of each legal-move slot in each Black decision state at the first planning step, from exact backward induction; the chosen minimum-$G$ slot is marked in bright red and slots beyond the legal list are hatched. Rows are positions in compact board notation, split over two columns. The values are those of the declared model, not estimates.](../figures/hexapawn_policy.png){#fig:hexapawn-policy}

![Exact Hexapawn agents (M0) against a uniform and a perfect opponent, 500 games per bar; grey bars are against the uniform opponent and black bars against the perfect one. Because Hexapawn is a second-player win, the black agent wins every game and the white agent's empty bar against perfect play is the solved value, not a failure.](../figures/hexapawn_results.png){#fig:hexapawn}

## Endgames with tablebases (M2–M4) {#sec:endgames}

Retrograde analysis [@thompson1986retrograde] solves KQK, KRK and KPK exactly
with a vectorised move generator. That generator agrees with the general rules
oracle on sampled positions, successors, promotions and terminal verdicts.
Symmetry reduces the tables to 46,137, 50,015 and
165,676 canonical positions. The longest White-to-move mates are
10 moves in KQK and 16 in KRK; both are the
literature values and serve as golden checks. In KPK, 62,480 of
81,664 White-to-move positions are wins. The distribution of mate
lengths over the won positions shows how the three endings differ in
difficulty (@fig:endgame-dtm). KQK mates are short and tightly bunched, KRK
mates spread over a longer range, and KPK mates, which must promote the pawn
first, have the longest tail.

![Distance to mate in the solved tablebases (M2–M4): the number of canonical won White-to-move positions at each mate-in-$n$, for KQK, KRK and KPK, with each panel's title giving its counts of wins and, for KPK, draws. Exact counts from retrograde analysis.](../figures/endgame_dtm_histograms.png){#fig:endgame-dtm}

The tables are tier-T-B sidecars: byte-deterministic files whose SHA-256 the
GNN document records, which the manifest in turn pins. Each endgame model's
hidden factor is the canonical White-to-move position, plus absorbing WIN,
DRAW and FORFEIT states; its controls are legal-move slots. The defender is
modelled as tablebase-optimal: Black prefers a draw when one is available
and otherwise maximises the distance to forced mate, while White
minimises it. The agent plans by exact sparse backward induction of
@eq:exact under the chosen defender policy and finite horizon. With its own
model, the agent mated in 500 of 500 KRK and
500 of 500 KQK positions against the optimal
defender, with mean regret 0.00 moves relative to the
tablebase distance. On 2,000 KPK positions its result class (win,
or not a win) agreed with the tablebase in 2,000, with mean regret
0.076 moves to a winning promotion. Model misspecification matters: an
agent that assumes a uniformly random defender mated the optimal KRK defender
in only 70 of 500 positions.
The failures are broken down by the assumed defender, the precision and the
horizon in @fig:endgame-failures.

![Share of sampled KQK and KRK starts without a mate against the tablebase-optimal defender (E3). Each group compares the agent's assumed defender, own-choice precision, and full or half planning horizon. With the correct defender model and full tested horizon, the observed failure share is zero. Some half-horizon configurations fail even with that defender model, particularly in KRK. The zero labels represent observed results.](../figures/endgame_mate_failures.png){#fig:endgame-failures}



---



# Opponent inference and selective search on the full board {#sec:fullboard}

## Opponent types and the reply likelihood {#sec:fullboard-types}

The full-board model (families M5 and M6) observes the board and makes
uncertainty about its opponent explicit. Its eventual outcome forecast reflects
the limits of search and evaluation. Hidden factor `s_f68` is the opponent's type, one of
4 hypotheses: a uniform random mover, a materialist, a positional
player and a tactician. A type is a precision $\beta_k$ (zero for the uniform
type, 3.0 for the others) and a weight vector $W_k$ over
7 deterministic, colour-antisymmetric features: material,
piece-square placement, mobility, king safety, pawn structure, threats against
pieces en prise, and an endgame term that drives the losing king to the edge.
The reply likelihood is

$$
P(o_{68} = a \mid s, k) = \frac{\exp\big(\beta_k\, W_k \cdot f(s \cdot a)\big)}{\sum_{a' \in \mathcal{A}_{\mathrm{legal}}(s)} \exp\big(\beta_k\, W_k \cdot f(s \cdot a')\big)},
$$ {#eq:reply}

computed only over oracle-legal replies, with $f$ taken from the mover's side.
To update a belief, let $q_k$ be the current mass on type $k$ and $x'$ the
position reached by the agent's move. Write $L_k(r\mid x')$ for @eq:reply
and $m_q(r\mid x')$ for its mixture. A reply that several types would make
contributes little evidence for separating them. A reply much more likely
under one type shifts the posterior toward that type:

$$
m_q(r\mid x') = \sum_k q_k L_k(r\mid x'),
\qquad
q'_k = \frac{q_k L_k(r\mid x')}{m_q(r\mid x')}.
$$ {#eq:type-update}

The belief is updated after observed replies. Inside search, the same rule
computes the belief that would follow a hypothetical reply. Along with the
rule state, the current belief is sufficient for prediction under the
stationary-type, Markov reply model. The rule state and the policy-dependent
transition kernel are defined in Supplement S4 (@sec:supp-formalism).

In game-search terms this is opponent-model search with uncertainty over
the model. Replies are predicted from a model of the opponent's evaluation
rather than by minimax [@iida1993potential], and the uncertainty about
which model is right is carried as a posterior and averaged over, as
Bayesian opponent modelling does in poker [@southey2005bayes]. As its
precision grows, a type approaches a one-ply maximiser of its weighted
features; at zero precision it is the uniform type. The declared types lie
between these limits.

## Outcome and evaluation preferences {#sec:fullboard-preferences}

The outcome factor `s_f69` (loss, draw, win from the agent's side) is
observed at the end of the game. At the planning horizon its prior is
logistic in the agent's evaluation $e = W_{\mathrm{eval}} \cdot f$, with slope
0.6 per pawn and a draw band of 0.5 pawns. It is a
heuristic forecast at a nonterminal leaf. Terminal checks use the rules
and game history to assign a point-mass outcome. The cheaper check at
reply leaves can miss stalemate, as discussed in @sec:disc-limitations.
A second preference modality, `o_m70`,
is a readout of $e$ in 161 bins spanning
$\pm$40 pawns, with a linear log preference of slope
0.3 per pawn. This is the layered preference of the
specification. The implementation clips $e$ to the declared range and
interpolates the negative log preference between bin centres. This readout
can separate moves whose predicted win probabilities are already similar.

## Planning over legal moves and predicted replies {#sec:fullboard-planning}

For a root move $u$ followed by a reply, the planner uses the mixture in
@eq:type-update. The information term can be written in two equivalent ways:

$$
I_q(K;R\mid x,u)
= \sum_k q_k D_{\mathrm{KL}}(L_k\Vert m_q)
= H(m_q) - \sum_k q_k H(L_k).
$$ {#eq:type-information}

All the terms of @eq:type-information condition on $x'=F(x,u)$ and the current
belief. The mutual information is exact over all legal replies for these
declared distributions. A terminal or one-ply move receives only its leaf
preference cost. At two plies, write $L(z)$ for the outcome and evaluation
preference costs of the reply leaf $z$. The declared score is

$$
G_2(x,u,q)=\sum_r m_q(r\mid x')L(F(x',r))
             -\omega I_q(K;R\mid x,u).
$$ {#eq:fullboard}

The declared agent uses $\omega=1$. For two candidate moves $u$ and $v$
under the uniform habit, the posterior log odds of $u$ against $v$ are
$\gamma[G(v)-G(u)]$. The cover reports this score difference before
precision scaling. It compares actions at the same root. The separate
heuristic forecast conditions on the selected move and estimates the
outcome of play. The score gap alone gives no win probability.
For horizons beyond 2 plies, the expected continuation supplies
the downstream costs. It averages recursively evaluated own moves under a
softmax and carries the posterior from each retained reply into that branch.
The finite recursion is given in @eq:beam-recursion.

The reply beam keeps the replies most probable under the type-posterior
mixture and renormalizes their weights for the continuation. Information
gain continues to use all legal replies. At a subsequent agent node the
own-move beam keeps moves ranked highest by the static evaluation. Beams make
the recursion a bounded approximation of sophisticated inference, in the
family of tree-search formulations that avoid enumerating policies
[@fountas2020deep; @champion2022branching]. Unlike Monte Carlo tree search,
they are chosen deterministically, so the plan and its cost can be
reproduced move by move.

At the root the planner reports $Q(u)=\sigma(-\gamma G)$ over its
candidates, corresponding to a uniform habit. The declared precision is
16. It selects the lowest-$G$ move, breaking ties in sorted UCI
order. At positive precision this is also a maximum-posterior move. A
played move can be audited from its preference cost, information term,
and expected continuation, together with the diagnostic risk and ambiguity,
outcome forecast, type posterior, and leading alternatives. These appear in
PGN comments and UCI `info` lines.

## Why the objective separates costs and information gain {#sec:fullboard-objective}

The objective of @eq:fullboard departs in two ways from the KL risk of @eq:efe with the
specification's placeholder preferences. Each departure answers a failure we
measured (ablation A1, @tbl:evidence).

**Soft preferences reward outcome entropy.** Against
$\sigma(-2, 0, 2)$, which places 0.117 of its mass on a draw, a
certain win has KL risk 0.143 nats and a 97.55% win only
0.087 nats. An agent with these preferences declined a
mate in one (it played Ra5 instead of Ra8#) and left a hanging
queen (Qd3 instead of Bxg5), because the information gain
about the opponent outweighed the queen. Sharper preferences, with log
preferences of -8, 0 and 8 nats for loss, draw and win,
solve both positions.

**KL risk saturates near certainty.** Even with sharp preferences, once
$p(\text{win})$ approaches one the KL risk of different moves differs only in
the shape of vanishing loss and draw tails and is not monotone in
$p(\text{win})$. From K+Q+R against a lone king, with a random opponent, the
KL-risk agent mated in 3 of 4 games and took
81.8 plies on average. Expected cost, which is linear in the
outcome probabilities, mated in 4 of 4
(16.5 plies). The declared model, which adds the evaluation
readout, mated in 4 of 4
(5.0 plies).

There are two entropy quantities here. The outcome diagnostic uses the
marginal entropy of the predicted win/draw/loss probabilities. The ambiguity
diagnostic uses square-channel entropies at the leaf. A mutual-information
identity requires a shared observation channel for both terms
(@sec:bg-aif). The declared objective uses expected preference cost and
keeps the explicitly computed information about opponent type. The
ablation compares these choices for this forecast and these positions.

An analogous expected cost can enter control as inference through a
negative log-likelihood of optimality [@levine2018reinforcement]. The common
expected-cost component helps explain the relationship between these
objectives [@millidge2020relationship]. The reply-information term and the
outcome forecast are separate modelling choices. The observed mating
differences motivate the chosen objective in this model family.

The document declares the choice
(`state_information_gain: excluded`), the agent still reports the excluded
quantity for every move, and a document can switch it back on.

Other objectives divide the outcome-entropy and epistemic terms
differently. Examples are a generalised free energy in which preferences
over outcomes belong to the generative model [@parr2019generalised] and a
constrained Bethe free energy whose epistemic drive comes from message
passing [@vandelaar2022active]. They were not tested. The ablation shows
only that, in a win/draw/loss outcome space, the choice of objective
changes play.

## Measured play and opponent-type identification {#sec:fullboard-results}

The decomposition behind the agent's choice in three positions is shown in
@fig:decomposition, and one seeded game against each synthetic opponent in
@fig:posteriors. The uniform, positional and tactical types are identified within a
few moves. The materialist game ends with the agent's mate after eleven
opponent moves, before the materialist and positional hypotheses separate:
the two types differ only when material is at stake. Over 8 games
per type (E5), the posterior mode was correct for the uniform type in
8, the materialist in 7, the positional
player in 8 and the tactician in 8. Against
the baselines the agent won 10 of 10 games against a
random mover and 10 of 10 against the greedy material
player, with 0 illegal moves in 652 re-checked plies.
These opponents are synthetic and the counts are not ratings; ratings are in
@sec:ratings.

![Why the agent chose its move, in three positions: the expected free energy of the eight lowest-G candidates, as differences from the chosen move (bright red label). Dark grey bars are differences in expected cost, dark red bars the negated difference in information gain about the opponent's type, and the black tick the total difference in G. Pragmatic cost decides all three positions; the epistemic term is visible but small, and largest in the queen-en-prise position.](../figures/efe_decomposition.png){#fig:decomposition}

![The opponent-type posterior after each observed opponent move, in one seeded game against each synthetic type (panel titles), updated by Bayes' rule with the reply likelihood of @eq:reply. The true type's line is drawn thicker and the dotted line marks the uniform prior. The uniform, positional and tactical types are identified within a few moves; the materialist game ends in mate before that type separates from the positional one, because the two differ only when material is at stake.](../figures/opponent_posteriors.png){#fig:posteriors}



---



# Belief updates with hidden boards and noisy observations {#sec:hidden}

Two families make part of the board itself hidden. The oracle supplies the
legal hypotheses over which each model normalizes its posterior. Exactness
here refers to enumeration and conditioning within the declared likelihood,
defender policy, and supported states.

## Blind rook endgame: Kriegspiel KR vs K (M9)

White has a king and a rook but cannot see the Black king, and a referee
answers White's attempted moves. The rules are a documented simplification of
Kriegspiel umpiring restricted to this material
[@bolognesi2003kriegspiel; @ciancarini2009kriegspiel]:

- An attempt that is illegal on the true board is announced *illegal*, and
  White tries again.
- A legal move is followed by *checkmate*, *stalemate*, a *check* by rank or
  file, or silence.
- Black's moves are announced only if the king captures the rook, which is a
  draw.

The hidden factor is the Black king's square (64 values). The referee's
likelihood is a deterministic function of that square, given White's pieces
and the attempt. Black's move follows a declared stochastic defender. The
belief is exact: correction multiplies by the referee's likelihood, and
prediction pushes the belief through the defender's transition. Because the
defender keeps every legal move in its support, the true square never loses
probability mass; the smallest mass it received in the experiments was
0.0026.

For each admissible attempt $a$ the agent predicts the referee's response
distribution $q(r \mid a)$ and scores

$$
G(a) = \sum_r q(r \mid a)\, c_r(a) - \mathrm{H}\big[q(r \mid a)\big],
$$ {#eq:kriegspiel}

where $c_r$ is the expected negative log preference of what follows response
$r$. Preferences cover mate, losing the rook, and two layered confinement
readouts: the area of the rook-bounded region that holds the king, and the
distance between the kings. Because the referee is deterministic given the
square, the information gain about the king's square is exactly the entropy of
the predicted response. An attempt the agent expects to be refused can
therefore be worth making.

Against the uniform defender, over 30 seeded starts with a cap of
60 White moves:

- The agent mated in 19 games (mean 25.6 White
  moves), making 2.0 illegal attempts per game on average.
- The same agent without the information term mated in
  2 games.
- Random admissible attempts mated in 0 games and lost the rook
  in 22.

The intervention isolates the referee-information term while holding the
confinement preferences fixed. Its observed benefit is the increase in
mates in this restricted ending, with the declared referee, defender,
and move cap. The resulting belief trace for one seeded game is shown in
@fig:kriegspiel. The identity in @eq:modal-risk-identity explains why
reply entropy equals information gain for this deterministic observation
channel.

![The exact belief over the hidden Black king's square at successive White turns of one seeded blind KR vs K game (M9), on one shared logarithmic colour scale; each panel title gives the number of squares still possible, and the cross marks the true square. The belief never loses the king and contracts from dozens of squares to the first rank as refused attempts and the referee's announcements prune it; this game does not reach mate within the move cap.](../figures/kriegspiel_belief.png){#fig:kriegspiel}

## Perception with a noisy board camera (M10) {#perception-m10}

The perceptual model differs from the full-board model in exactly one
declaration. The tied likelihood `A_sq` becomes a synthetic camera confusion
matrix, with confusions between similarly shaped pieces and between colours,
governed by a noise parameter. The family check verifies that every other
declaration is identical to the full-board document. Given a noisy reading of
the board after the opponent's move, the agent computes the exact posterior
over the opponent's *legal* replies,

$$
P(r \mid o) \propto \sum_k q_k\, P(r \mid s, k) \prod_{\text{sq}} A_{\text{sq}}\big[o_{\text{sq}}, (s \cdot r)_{\text{sq}}\big],
$$ {#eq:perception}

and uses it in the type update. The expression conditions on the preceding
rule state and enumerates its one-step legal replies. An error model for
actual cameras would require measured likelihoods, including any dependence
among square errors. Here the simulation controls the noise and the rules
constrain which joint board changes can explain it. At noise
0.4, decoding each
square independently and then checking legality identifies the reply in
62.1% of 174 opponent moves, while the model-based
posterior over legal replies identifies 91.4%. The mean
posterior on the opponent's true type is 0.38 with the naive
decoder and 0.98 with the model. The rules of chess act as
the structural prior that makes noisy perception decodable. The confusion
matrix is synthetic and is not measured from any real board-recognition
system. The noise level is swept in @fig:perception.

![Decoding the opponent's reply from a noisy camera (E9, M10): reply identification accuracy (a) and posterior on the opponent's true type (b) against the per-square misread probability. Naive per-square decoding (grey, dashed) degrades quickly; the model's exact posterior over legal replies (charcoal) stays accurate, because the rules of chess act as a structural prior on what the camera can have seen. The confusion matrix is synthetic.](../figures/perception_e9.png){#fig:perception}



---



# When deeper search and information-seeking moves help {#sec:cognition}

Three families sit on top of the full-board model and reuse its planner and
oracle.

## Selective look-ahead under evaluation uncertainty (M7, E4) {#selective-look-ahead-m7-e4}

Choosing how much to compute is itself a decision [@russell1991right;
@lieder2020resource]. In M7, the hidden state is the shallow-search rank of
the move a reference search would choose. A free readout (the gap between the
two best shallow $G$ values) informs it, and a readout that must be bought
(the deep search's choice) informs it further. Let $q$ be the posterior over
the reference move's shallow rank after observing the gap. With no query,
the model assigns correctness probability $p_0=q(0)$. Its calibrated
deep-search confusion matrix gives $p_d=\sum_s q_s A_{\mathrm{deep}}(s,s)$,
the predicted probability of choosing the reference. Let $c_w,c_r$ be
the preference costs of a wrong and right choice, and $c_d-c_0$ the
additional compute preference cost. The implemented query criterion is

$$
I_q(S;Y_{\mathrm{deep}})+(p_d-p_0)(c_w-c_r)>c_d-c_0.
$$ {#eq:compute-query}

The left side combines information about the hidden rank and the predicted
change in correctness cost. A tie leaves the shallow choice in place.
The reference is the configured deeper search, which provides a repeatable
comparison for the decision to spend compute. @hay2012selecting formalize
which simulations to run before acting. @callaway2022rational study how
people adapt planning to resource constraints. This agent evaluates one
possible deeper query at each move. Its likelihoods are Dirichlet-smoothed counts
from a recorded calibration run, whose data file's digest the document
records, and the family check re-derives them bit for bit. In the metareasoning
experiment, the agent queried the deep search on 30% of
positions. Its choice agreed with the deep choice on 73% of
positions, against 60% for always-shallow, at
0.59 s per move against 1.50 s for always-deep
(@fig:metareasoning). The rule is myopic: it weighs one deeper search, not a
sequence of them, and the likelihoods that drive it come from one recorded
calibration run. Policies that plan over several computations
[@hay2012selecting] were not tested.

![Selective look-ahead (M7, E4). Panel (a) gives the share of tested positions where each policy agrees with the configured reference search. Panel (b) gives mean wall time in seconds per move on the recorded machine. The query rule compares expected correctness cost and information against the additional computation cost. Agreement measures reproduction of this reference's choice.](../figures/e04_metareasoning.png){#fig:metareasoning}

## Planning with persistent strategic regimes (M8, E7) {#regime-level-planning-m8-e7}

Following deep temporal models [@friston2017deep], a strategic level holds a
hidden situation (initiative, balanced, winning, pressure) and a plan (attack,
consolidate, convert, defend). Its observations are deterministic level-2
summaries of the board: phase, material balance and king danger. A plan
persists with a declared commitment and changes the situation it acts on; the
plan with minimum expected free energy matches the situation, which the tests
check for all four situations. Top-down, the plan belief mixes per-plan
evaluation weights for the unchanged full-board planner. These matrices are
declared assumptions, not fitted values.

In the hierarchy ablation (E7), flat and hierarchical agents at the same
level-1 horizon each played 2 games against each baseline. Both won
2 and 2 of them against the typed
tactician and 2 and 2 against the
greedy material player, at 0.113 and 0.098 s per
move. Over 51 level-3 updates the plan was attack in
49% and convert in 49%, with 7
switches. The trace of the first game shows the plan following the situation
(@fig:plan-trace). The belief favours attack from the first update
(0.78) and sharpens to 0.99 through the opening,
even after the agent goes ahead in material. At ply 24, with
the game in the middlegame and the agent still ahead, it moves to convert
(0.70). The level-3 model therefore acts and costs almost
nothing, but these opponents are too weak for it to change a result; the
experiment is a working test of the hierarchy, not evidence that it helps.

![The level-3 plan belief of the hierarchical agent (M8) at each plan update of its first game in E7, stacked over the four declared plans. Attack dominates through the opening; once the observed phase reaches the middlegame with the agent ahead in material, the belief moves to convert. One game, against a weak opponent: an illustration of the mechanism, not a measure of its value.](../figures/e07_plan_trace.png){#fig:plan-trace}

## Mirror-Opponent Inference (M11, E11)

M11 adds a fifth opponent type, *mirror*: an active inference agent with this
agent's own evaluation and preferences, planning one ply from the mover's side.
The observing agent applies inverse planning to this model-based action
likelihood [@baker2009inverse]. The mirror itself draws from a Boltzmann
distribution over one-ply costs with the shared evaluation and preferences.

Game search has a longer history of recursive opponent models, in which
the model of the opponent can contain the opponent's model of the searcher
[@carmel1998pruning]. The agent-modelling literature treats such recursion
and inference over a set of types as distinct families
[@albrecht2018autonomous]. M11 joins them at the shallowest level. The
mirror is one type among five. It scores its replies by one-ply expected
cost under this agent's evaluation and preferences, and it does not itself
model its opponent.

When the
depth-one agent faced the depth-zero agent, its posterior put
0.56 on mirror and 0.44 on the tactician. Because the mirror scores replies with the same
features as the tactician, the two types are hard to tell apart, and the
experiment reports that ambiguity rather than hiding it.

## How the epistemic weight affects probing moves (E6) {#epistemic-weight-ablation-e6}

Declaring `parameter_information_gain: excluded` removes the opponent-type
information gain from $G$ while still reporting it. Across the probing
experiment's 163 decisions, the epistemic term changed the chosen
move in 3.1% of them, at a mean pragmatic cost of 0.069 nats.
The type-entropy drop per opponent move was 0.098 nats with the term
and 0.090 without it, and the median number of opponent moves
needed to identify each type was the same in both conditions
(@fig:probing). Within the
preference scale of @sec:fullboard-objective, probing is rare and cheap: the
term acts as a tie-breaker among nearly equal moves. Against these synthetic
opponents, whose moves are informative whatever the agent plays, it buys
little extra identification speed. Whether probing pays off against
opponents whose types are harder to distinguish is tested next
(@sec:probing-distinguishability).

![Probing (E6): the full-board agent with the opponent-type information gain in $G$ (dark red) and with it excluded (dark grey). (a) Mean drop in the entropy of the type posterior per opponent move, in nats; (b) the median number of opponent moves before the posterior's mode is the true type, against each synthetic type. Synthetic opponents only; the effect of probing against harder-to-distinguish types is not measured.](../figures/e06_probing.png){#fig:probing}

Two features of the setting predict a small effect. The information gain
is the mutual information between type and reply [@lindley1956measure], so
it is bounded by the entropy of the type posterior, and that entropy falls
within a few moves against these opponents (@sec:fullboard-results).
Information-based criteria also assume that the hypothesis space is
correct [@mackay1992information]. Type-based methods are known to predict
wrongly when the type space is wrong, and their beliefs cannot reveal that
it is [@albrecht2018autonomous].

## Probing under Type Convergence (E17) {#sec:probing-distinguishability}

A common intuition holds that information-seeking matters most when the
evidence is ambiguous. E17 tests how the benefit of the declared epistemic
term changes as the simulated opponents become harder to tell apart. Each
typed opponent's feature weights are shrunk toward the mean of the three
typed opponents by a factor $s$, and the agent's hypotheses are shrunk with
them, keeping the agent's likelihood matched to the sampler. The uniform
type remains in the agent's prior as a possible explanation. The true
opponent is drawn from the three typed policies. On
64
fixed positions, the mean Jensen–Shannon divergence between the typed reply
distributions falls from 0.1653 nats at the declared types to
0.0615, 0.0141 and
0.0011 at $s$ = 0.5, 0.8
and 0.95. This pairwise divergence summarizes how separated
the likelihoods are. The agent's information gain at a decision is instead
the generalized Jensen–Shannon divergence of the likelihoods weighted by
its current posterior (@eq:type-information; [@lin1991divergence]). On the fixed
positions, the information one reply carries under an equal prior over
the three typed hypotheses falls from 0.2272 to
0.0015 nats (@fig:probing-distinguishability).
Identical type-conditioned reply distributions would give zero information
about which of those types replied. The independent uniform hypothesis can
remain distinguishable from that group. The declared horizon-two agent, with
epistemic weight $\omega$ of 0, 1, 4 or 16, played
1536 games against the three typed opponents,
96 for each combination of $s$ and
$\omega$. A matched unit holds shrinkage, true type, opening, colour, and seed
fixed across weights, with $\omega=0$ as the reference. The historical
bootstrap resamples complete units within each shrinkage and true-type
stratum and applies the same draw to every weight. This keeps the common
opening, side, and sampled opponent variation in the comparison.

Against the declared types, probing helps. With $\omega$ = 16 the true
type's posterior after ten opponent moves is 0.98
against 0.91 without the term, a benefit of
0.065
[0.027,
0.106]. The move at which the type is
stably identified comes 0.66 opponent
moves sooner, an interval of [-0.17,
1.49] that includes zero, consistent
with the limited identification result in E6. The experiments use different
identification summaries. E17's stable identification is the first reply from
which the modal type stays correct through the observation window. The
measure carries the last belief after an early finish and records a value
one beyond the window when the type is still unidentified. As the types
converge, the posterior after ten moves without the term falls to
0.77, 0.55 and
0.33, the last barely above the third that is chance
among the typed hypotheses. The slope of the $\omega$ = 16 posterior benefit
against $s$ is
-0.0672 [-0.1176,
-0.0179] per unit of shrinkage. The fitted trend
declines over the sampled grid, despite nonmonotone cell estimates. At
$s$ = 0.95, the $\omega$ = 4 posterior
benefit is 0.015
[0.002,
0.029]. This small gain is exploratory
because the intervals are unadjusted across weight-by-shrinkage contrasts.

The agent does not stop probing; what it can buy shrinks
(@fig:probing-cost). At $\omega$ = 16 it changes
17.2%, 19.1%,
18.4% and 8.7% of its
decisions across the four values of $s$. The expected information bought per
decision falls from 0.018 to 0.008
nats, while the expected cost paid falls only from 0.131
to 0.052 nats. When the likelihoods agree on a reply
distribution, the posterior on those hypotheses stays proportional to its
prior. Near agreement, the extent of separation depends on the reply
likelihoods and the current type belief at that position. The best
move's advantage over the average grows from 1.5 to
4.6 times as the types converge, but the absolute
information on offer falls on the reference positions. Lindley's expected
information quantifies the opportunity to learn [@lindley1956measure].
Its value for play also depends on whether using that information changes
a consequential future choice.

Every score contrast interval includes zero. The agent scored a win in
1533 of 1536 games. The material rule adjudicated
120 games at the move cap. Across
384 paired games $\omega$ = 16 changed the
identification move in 55.2% of pairs but the score in only
0.5%. In at least one comparison the changed play took
longer to finish: at the
declared weight against the declared types, the plies saved are
-3.7
[-6.3, -1],
a delay rather than a saving. The declared weight also changes
10.8% of decisions here, against E6's
3.1%. The timing of the changed choices is consistent with
the different game lengths contributing. 90%
of the changes fall beyond the 30 plies that E6's games lasted, at
a median ply of 54.5, where the term breaks
near-ties in won endings. The opponents are synthetic and weak, the agent
plans two plies, and the precision axis (types blurring into noise rather
than into each other) was not run. A test where identification decides the
result needs stronger opponents, or a game in which private information
conceals the type for longer, such as poker [@southey2005bayes] or
Kriegspiel (@sec:hidden).

![Probing as synthetic opponent types converge (E17). Panel (a) shows mean pairwise Jensen–Shannon divergence, information under an equal prior over typed opponents, and probing headroom on fixed reference positions, in nats per reply on a log scale. Shrinkage ticks in panels (a), (c), and (d) are spaced by $-\log_{10}(1-s)$. Panel (b) shows the mean posterior of the true type by observed replies, with 95% bands for the reference and strongest weight. Panel (c) shows the change at ten replies relative to the reference. Panel (d) gives the change in game points. Each contrast uses matched opening, colour, true type, and seed within shrinkage. Intervals are unadjusted 95% bootstrap intervals. The highest-shrinkage posterior gain at the middle weight is exploratory, and all score intervals include zero.](../figures/probing_distinguishability.png){#fig:probing-distinguishability}

![What probing costs (E17), against the shrinkage $s$ with ticks spaced by $-\log_{10}(1-s)$. Panel (a) shows the share of decisions on which each epistemic weight chose differently from $\omega$ = 0 on the same evaluations. Panels (b) and (c) show the expected cost paid (dark grey) and the expected information about the type bought (dark red), in nats per decision, with 95% bootstrap intervals. Synthetic opponents under a matched model.](../figures/probing_cost.png){#fig:probing-cost}

### Paired forecast and game scores from archived games {#sec:probing-archived-scores}

The true-type posterior and stable identification capture different
aspects of belief. The former measures one coordinate, and the latter
uses the modal type over a time window. The archived posterior vectors
also support a check of the entire forecast at ten opponent replies.
We compute the multiclass Brier score as the sum of squared differences
between the four reported type probabilities and the one-hot true
type. Log loss is the negative log probability assigned to that type.
Both are lower for better forecasts. The uniform type is included in
the probability vector although the true types in these games come from
the typed subset. The difference is the strongest-weight value minus
the reference value for each matched pair, averaged at each shrinkage.

| Shrinkage $s$ | Brier difference | Log-loss difference | Game-score difference | Reaching reply ten, reference / strongest weight |
|---:|---:|---:|---:|---:|
| 0 | -0.0822 | -0.1146 | 0.000 | 86 / 88 |
| 0.5 | -0.0003 | -0.0180 | 0.000 | 93 / 90 |
| 0.8 | 0.0537 | 0.0613 | 0.000 | 85 / 90 |
| 0.95 | -0.0145 | -0.0186 | 0.000 | 89 / 93 |

: Differences within 96 complete matched game pairs per shrinkage. An earlier finish carries forward its last forecast. The reach counts show how often that convention was needed in each condition. {#tbl:probing-archived-scores}

The forecast scores in @tbl:probing-archived-scores improve most at the
declared types, worsen at an
intermediate shrinkage, and show small estimated gains at the highest
shrinkage. These are exploratory point contrasts. Carrying forward a
forecast at an early finish makes the estimand a comparison of the two
policies' ten-reply records with the specified boundary rule. It differs
from conditioning on games that survive to ten replies, which would use
different subsets for the two weights. Across the reported shrinkage
levels, the mean game-score contrasts for the strongest weight are zero.
At the declared types the pairs with a changed score offset each other.
The companion comparison in @fig:probing-archived-scores shows support
for each checkpoint alongside the contrasts. The posterior, forecast
scores, and game outcomes provide separate
evidence about the consequence of weighting information.

```{=latex}
\clearpage
```

![Archived paired forecast and score differences (E17). The strongest weight is compared with the reference over 96 complete pairs per shrinkage. Shrinkage ticks are spaced by $-\log_{10}(1-s)$. Panels (a) and (b) plot the mean multiclass Brier and log-loss differences at reply ten, with lower values favouring the strongest weight. Panel (c) shows the paired game-score contrast in points. Panel (d) counts games reaching the checkpoint in each condition. Earlier finishes retain their last forecast. All displayed score differences are exploratory point estimates.](../figures/probing_archived_scores.png){#fig:probing-archived-scores}



---



# Parameter learning from games and planning in minichess {#sec:learning}

## Estimating opponent precision and opening habits (M12) {#learning-from-games-m12}

The opponent precisions $\beta_k$ and the habit $\mathbf{E}$ are parameters of
the generative model, and they can be estimated from game records with the
same likelihood the agent uses for inference (@eq:reply). The learning module
fits $\beta_k$ by maximum likelihood over legal-move softmaxes, with
game-level bootstrap intervals. Each fit holds the feature weights fixed.
Rescaling a type's utility and inversely rescaling its precision produces
the same likelihood, so the numerical precision is meaningful relative to
the declared scale. For a labelled type, the fitted criterion is the sum
of negative log probabilities of the played replies over their legal
move lists. The module learns opening habits as Dirichlet
posteriors and scores the opponent-type posterior with the Brier score
[@brier1950verification] and the expected calibration error
[@guo2017calibration]. It reads any user-supplied PGN offline; no game
database is shipped.

The evaluation separates finding the most likely type from assigning
accurate probabilities. Top-label expected calibration error bins the
largest reported probability into equal-width bins and averages the
absolute difference between bin confidence and empirical accuracy, weighted
by the bin count. The multiclass Brier score sums squared errors against
the one-hot type label, and log loss uses the log probability of that
label. These scores refer to the opponent-type forecast. The heuristic
win/draw/loss forecast of @sec:fullboard-preferences has a different target.

In a parameter-recovery study on synthetic games from opponents of known type,
the estimates for a materialist with true $\beta = 3$ averaged
2.97, and for a positional player with true $\beta = 1$
0.97. The 95% bootstrap intervals covered the true value less
often than nominal: in 2/4, 3/4, 4/4 and
3/4 replicates for the four configurations
(@fig:beta-recovery). Game-level bootstraps
over 12-game corpora are narrow. We report this as a limitation
rather than adjusting the intervals. In the matched synthetic evaluation,
top-label calibration summaries improve at the later checkpoints as the
posterior concentrates. Sample sizes and the known generating types
limit how far that pattern carries. After fifteen observed opponent moves its accuracy
is 0.97 and its expected calibration error 0.018; after
one move these are 0.38 and 0.164 (@fig:reliability).

![Recovery of the opponent precision $\beta$ (M12, E10): the maximum-likelihood estimate (dot) and 95% game-level bootstrap interval (line) for each replicate corpus of synthetic games, for materialist and positional opponents at two true precisions (dashed). Estimates centre on the truth; the intervals are too narrow to cover it at the nominal rate. Synthetic opponents of known type, not human games.](../figures/e10_beta_recovery.png){#fig:beta-recovery}

![Calibration of the opponent-type posterior on synthetic games (E10), after one, three, five, ten and fifteen observed opponent moves (panels): the observed frequency of the predicted type against the predicted probability, marker area proportional to the games in each bin, expected calibration error in each panel title. The dashed diagonal is perfect calibration; sparse bins account for most of the scatter early in the game.](../figures/e10_reliability.png){#fig:reliability}

## Testing the shared planner in Gardner minichess (M1) {#gardner-minichess-m1}

To test reuse of the planning recursion under a different board and action
set, a generic $W \times H$ rules engine plays Gardner's 5×5 minichess under the rules
of @mhalla2013gardner, who weakly solved the game as a draw. Configured as
8×8, the engine agrees with the standard oracle's legal moves on sampled
positions. Its perft counts from the Gardner start position (depths 1–4:
7, 53, 506, 4,775) are
self-computed and reproduced by an independent brute-force generator; we found
no published reference. A board-generic planner runs the same EFE recursion as
the full-board planner and reproduces the tested full-board decisions when
given the same rules and configuration. Gardner uses its own board
declaration and legal moves. The shared component is the recursion, with
separate validation under each ruleset. Against the baselines the minichess agent won
10 of 10 games against a random mover and
10 of 10 against the greedy material player, with
0 illegal moves.



---



# Computational cost across model tiers and planning horizons {#sec:complexity}

A generative model of chess is only useful if inference in it is tractable,
and tractability depends on what the declaration leaves implicit. This section
accounts for cost three ways (experiment C1): exactly, from each parsed
document's declared factors and tensors; with the resource estimator that ships
in the pinned GNN package [@gnn2026repo]; and by measurement with the rules
oracle, replayed in python-chess [@fiekas2026pythonchess] as an independent
check.

## Storage and dense arrays across model tiers {#what-each-representation-tier-avoids}

| Model | Tier | log~10~ states | log~10~ declared entries | Inline values | Sidecar bytes | GNN estimate (KB) |
|---|---|---:|---:|---:|---:|---:|
| Hexapawn (black) | T-A | 1.6 | 3.9 | 8,248 | 0 | 32.6 |
| KQK | T-B + T-C | 4.3 | 10.1 | 40 | 369,664 | 4.60e+07 |
| KRK | T-B + T-C | 4.3 | 10.0 | 27 | 400,689 | 4.33e+07 |
| KPK | T-B + T-C | 4.9 | 10.9 | 17 | 1,325,986 | 3.39e+08 |
| Kriegspiel KR vs K | T-C | 5.4 | 4.2 | 8,403 | 0 | 166.7 |
| Gardner minichess | T-C | 30.3 | 30.8 | 449 | 0 | 2.547e+28 |
| Full board | T-C | 75.9 | 77.0 | 1,036 | 0 | 3.930e+74 |

: Exact accounting of selected packaged models from their parsed declarations:
the joint hidden-state size, the dense size of every declared tensor, the
values actually written inline, the bytes of any digest-pinned sidecar, and
the pinned GNN resource estimator's memory figure. Symbolic dimensions are
resolved by the bounds stated in the text. {#tbl:complexity}

The arithmetic behind the representation tiers is in @tbl:complexity. The
full-board document's factors span about 10^75.9^ joint
states, more than the 10^71.3^ of the raw square encoding because
of the castling, en passant, clock, type and outcome factors, and far more than
the roughly 10^44.7^ legal positions [@tromp2022positions]. A
dense transition over those states, indexed by the legal-move slot, would hold
10^151.9^ entries. The oracle handle replaces it, and the
document writes 1,036 values (8,288 bytes)
inline. The symbolic dimension `num_legal_moves` is bounded by the largest
known legal-move count, which both the oracle and python-chess reproduce on
the record position (218 and 218 moves). Gardner
minichess is smaller but still far from enumerable: 10^30.3^
states and a dense transition of 10^60.7^ entries. The
endgame documents are the opposite case. Their declared transition is about
10^10.9^ entries for KPK, but the solved table that the
document pins as a sidecar holds 1,325,986 bytes, because the
transition is sparse and the table stores only distances.

The GNN package's estimator agrees with exact accounting where both describe
the same tensors: for the endgame models its memory figure is the dense size
of the declared tensors at four bytes per element. For oracle-tier models it
reads the bounds the documents declare: `num_legal_moves` at 218 and
`num_board_states` at the joint board size. It therefore reports
3.930e+74 KB for the full board, the dense size of the declared readout
tensor at four bytes per element. That figure is the cost of the declaration,
not of the game it describes; the oracle replaces the tensor the estimator
measures. For all packaged models, @fig:complexity-estimator places the
estimator, the exact dense size and the bytes actually stored side by side.

![What each packaged model costs to hold, on a log scale of bytes: the pinned GNN resource estimator's memory figure (charcoal dots), the exact dense size of every declared tensor (hollow squares) and the bytes the document and its sidecars actually store (black bars). Where the three agree the model is held densely; for oracle-tier models the estimator now reads the declared dimension bounds and lands on the dense size of the declaration, while the document stores only the oracle handle; the endgame sidecars store a solved table far smaller than the dense transition they replace.](../figures/complexity_estimator.png){#fig:complexity-estimator}

## Branching factors and game length in the recorded games {#branching-and-game-length}

Over 200 seeded random games (65,579 positions),
the oracle's legal-move counts had mean 22.9 and maximum
73, and python-chess, replaying the same moves, produced an
identical histogram (@fig:complexity-branching). Random games are long: they
averaged 327.9 plies, only 31 ended in mate, and
74 reached the cap. Purposeful play is branchier and shorter. In
4 self-play games of the full-board agent (295
positions), the mean branching was 32.9 over a mean length of
73.8 plies, giving a Shannon-style tree of
10^111.8^ leaves, below Shannon's 10^120^
[@shannon1950programming] and Allis's 10^123^
[@allis1994searching] because the games were shorter than their assumed
lengths. The same arithmetic on random play gives 10^446.1^,
which shows how much such figures depend on the assumed length. The reference
perft counts that experiment V verifies give the exact effective branching
from the initial position: 20.0, 22.3 and
22.2 at successive depths. Every magnitude in this section is collected on one axis
in @fig:complexity-ladder.

![Branching and game length (C1). Panel (a) compares the share of sampled positions by number of legal moves in seeded random play and full-board self-play. The independent python-chess replay of the random games coincides with their plotted distribution. In this sample the self-play distribution is shifted toward more legal moves. Panel (b) shows the distribution of random game length in plies under the recorded termination cap.](../figures/complexity_branching.png){#fig:complexity-branching}

![Orders of magnitude on one logarithmic axis: what is enumerated or solved here (Hexapawn, the three endgames, the Kriegspiel joint state), what the full-board and minichess documents declare, the self-play game tree, and the cited estimates of legal positions and game-tree size. Charcoal bars are measured or computed here, grey bars are cited, and hatched hollow bars are dense tensors the representation never builds; the oracle replaces the largest of them.](../figures/complexity_ladder.png){#fig:complexity-ladder}

## Positions evaluated across depths and beam widths {#what-planning-costs}

The full-board planner's measured search effort is the number of feature
evaluations per decision. Counting calls makes repeated evaluations
visible and provides a machine-independent counter for this implementation.
Full-width policy enumeration grows exponentially with the horizon.
Tree-search formulations address this cost through selective expansion
[@champion2022branching; @fountas2020deep]. The counts below show how far
exhaustive expansion and beams take the full-board planner. On
8 fixed positions with mean root
branching 28.1, @tbl:planner-cost compares the measured counts with
an analytic model that assumes uniform branching $b$ and agent and reply beams
$B$ and $R$: $b$ at horizon one, $b^2$ at horizon two,
$b\,(b + R(b + B))$ at three and $b\,(b + R(b + Bb))$ at four.

| Horizon | Beams (agent / reply) | Mean | Range | Model at mean $b$ |
|---:|---:|---:|---:|---:|
| 1 | 4 / 4 | 28 | 19–44 | 28 |
| 2 | 4 / 4 | 810 | 400–1134 | 791 |
| 3 | 2 / 2 | 2282 | 1370–4318 | 2486 |
| 3 | 4 / 4 | 4253 | 2502–8430 | 4405 |
| 4 | 2 / 2 | 5472 | 3625–8276 | 5537 |
| 4 | 4 / 4 | 16611 | 11043–24937 | 16611 |

: Positions evaluated per decision by the full-board planner, by horizon and
beam width, against the analytic model evaluated at the mean root branching.
{#tbl:planner-cost}

The first two plies are exhaustive and cost $b$ and $b^2$. Beyond them the
beams cap the growth, so each further ply multiplies the cost by roughly the
beam width rather than by $b$ (@fig:complexity-planner).

This is the selective regime that Shannon contrasted with full-width
search [@shannon1950programming]. Alpha-beta pruning lowers the cost of
full-width minimax search while preserving its returned value
[@knuth1975alphabeta]. Here a beam changes which continuations contribute
to the expectation, and moves outside the agent beam may still receive
the preliminary static score needed for ranking. The cost of a beam planner
therefore says nothing about its quality on its own; the two have to be
measured together, which is what @sec:dimensions does.

```{=latex}
\clearpage
```

![Positions evaluated per decision against planning horizon (C1), on a log scale, for beams of four (filled circles) and of two (open squares): points are means over the fixed positions and bars their range; the dashed line is the analytic beam model at the mean root branching. The first two plies are exhaustive and cost roughly the branching factor and its square; beyond them each ply multiplies cost by roughly the beam width.](../figures/complexity_planner.png){#fig:complexity-planner}

## Limits of the accounting {#sec:complexity-limits}

These counts are deterministic, but they are not wall-clock costs: they count
feature evaluations and exclude legal-move generation and the free-energy
arithmetic. The estimator's figures are upstream heuristics with fixed
hardware constants and are recorded, not endorsed. Branching depends on the
policy that generates the positions, and neither random play nor four
self-play games resembles human or engine play.



---



# Internal strength ratings and search-cost tradeoffs {#sec:ratings}

The previous section (@sec:complexity) measured what planning costs; this one
and the next measure what it buys. This section rates the agents against each
other (E12) and fits strength against the compute a decision uses (E13). The
next (@sec:dimensions) moves one dimension of the generative model at a time to
see how strength responds.

## Cross-play protocol and internal rating model {#sec:ratings-pool}

The pool holds two baselines (a uniform random mover and a one-ply material
maximiser), the three typed opponents of the full-board model sampled at their
declared precision, the full-board agent at horizons one to four, the
cognition agents of @sec:cognition and two ablations. The random and greedy
baselines are programmatic. The typed opponents sample declared reply
likelihoods. The GNN agents bind their declared configurations from parsed,
manifest-checked documents. The core players meet in a full round robin and
the cognition and ablation players meet three anchors, 51
pairings in all. Each pairing plays 8 fixed openings once with
each colour, so colour is balanced and two deterministic agents play one
distinct game per opening and colour. A game still running 80
plies after its opening is adjudicated on material: a lead of at least
3 pawns wins and anything less draws. Of the 816 games,
510 ended in mate, 34 in stalemate,
10 by repetition and 262 by adjudication.

Ratings are Bradley–Terry strengths [@bradley1952rank] fitted by
minorisation–maximisation [@hunter2004mm] and placed on the logistic Elo scale
[@elo1978rating] with the random mover at zero. One virtual draw per pairing
keeps perfect records finite. Intervals come from 1000 bootstrap
replicates that resample games within each pairing [@efron1993bootstrap].
With internal ratings $R_i$ and $R_j$, the fitted expected score of
player $i$ is $(1+10^{(R_j-R_i)/400})^{-1}$. An observed win contributes
one point and a draw contributes half a point. This formulation models mean
score with a single strength parameter per player. A model of separate win,
draw, and loss probabilities would require an explicit tie component, as in
@davidson1970ties.

Rating systems built for large, changing populations carry each player's
uncertainty in the model itself, as a measure of each rating's
variability carried between updates [@glickman1999parameter] or as a
Gaussian belief over skill [@herbrich2007trueskill]. Whole-history rating
fits a dynamic Bradley–Terry model jointly over time [@coulom2008whr]. The
pool here is static and its schedule fixed, so we report one fit on the
recorded games. The bootstrap describes sensitivity to game variation within
the pairings. The reuse of fixed openings and swapped colours can induce
dependence across games and across pairings. These intervals therefore have
a schedule-specific interpretation. Comparisons of players without direct
games use the model's shared anchors.

## Internal rating ladder and bootstrap uncertainty {#sec:ratings-ladder}

The ladder is in @fig:elo-ladder. Search depth separates the field first: the
horizon-one agent rates 630 [568,
709] and the horizon-two agent 928
[858, 1021], above every baseline and typed
opponent; the typed tactician, the strongest of those, rates
420. Horizons three and four rate
951 and 995. The metareasoning agent of
@sec:cognition, which compares information and expected correctness cost with
the cost of another search query, has the highest point rating, at
1049 [931, 1207], while
evaluating 2610 positions per move against
6555 for horizon three. Removing the epistemic term
changes nothing measurable at the declared weight (927 against
928), as the probing experiment predicts. Neither does replacing
the declared objective with KL risk (939), even though that
objective failed to convert won endgames in @sec:fullboard-objective, which
these short games rarely reach. The plan hierarchy costs strength
(838). The theory-of-mind agent rates 964.
The cognition and ablation players met only three anchors, so their intervals
are wide and their places relative to horizons three and four are inferred
rather than played. The raw results behind the ladder are in
@fig:score-matrix: every pairing's mean score, and the schedule's structure,
a round robin among the core players and three anchors for the rest.

![Observed scores behind the ladder (E12). Each played cell gives the mean score of the row player against the column player over the fixed openings and both colours. A win is one point and a draw is half a point. The scale is centred at an even score of 0.50, which is printed as a value for played cells. Hatched cells show pairings without games. Players follow the recorded rating order.](../figures/score_matrix.png){#fig:score-matrix}

![Internal Elo ladder of the rated pool (E12). Dots show point ratings and lines show 95% bootstrap intervals from games resampled within pairings, with the random mover fixed at zero. Markers identify baselines, typed opponents, depth configurations, cognition configurations, and ablations. The metareasoning agent has the highest point estimate. The ordering is conditional on this opponent pool and opening schedule.](../figures/elo_ladder.png){#fig:elo-ladder}

The opening comparison (@fig:ga-strength) places these internal ratings
alongside the cost of evaluating moves across the search grid.

## How adjudicated games affect internal ratings {#sec:ratings-adjudication}

The material rule decides how unfinished games contribute to the ratings.
The comparison in @fig:elo-adjudication-sensitivity refits the same pool
under the recorded rule, with capped games scored as draws, and with those
games omitted. Without the
adjudicated games the horizon-two agent rates 767 and
the metareasoning agent 887. Scoring them all as draws
gives 513 and 577.
Metareasoning has the highest point rating under all three treatments.
Some nearby ranks change, including the ordering of the declared horizon-two
and no-epistemic agents. Omitting capped games changes the set of games in
the fit. The refits show how the treatment of unfinished games affects the
recorded comparison.

![Rating sensitivity to material adjudication (E12). Each row gives the internal Elo point rating for one player under the recorded material rule, with every capped game scored as a draw, and with capped games omitted. Rows follow the recorded rating order and every fit anchors the random mover at zero. Connecting lines span the three point estimates. The comparison shows sensitivity to the scoring rule for this schedule.](../figures/elo_adjudication_sensitivity.png){#fig:elo-adjudication-sensitivity}

## Internal strength against search effort {#sec:ratings-compute}

Across the depth family, internal Elo grows with the logarithm of the positions
evaluated per move (@fig:elo-scaling). A weighted line gains
150 Elo per decade [125,
181], or 45 per doubling
[38, 54], and
124 per ply of horizon [100, 154].
Against wall time the slope is 147 Elo per decade. Over all
9 GNN configurations, the cognition and ablation agents
included, the slope is 159 [138,
188] with a weighted error of 46 Elo.

The line hides diminishing returns. The second ply gains 298
Elo [240, 366] for 39.1
times the positions, 56 Elo per doubling. The
third gains 23 [-70,
125] for 6.0 times the positions,
9 per doubling, smaller than the second ply's
rate in a fraction 0.98 of bootstrap replicates. The
fourth gains 44 [-62,
157] for only 1.1 times the
positions, because the depth family narrows its beams as it deepens: horizon
four keeps two candidate moves and two replies where horizon three keeps four
of each. Head to head, horizon two scored 14.5 of
16 against horizon one, horizon three
9.5 against horizon two, and horizon four
8.5 against horizon three. The beam recursion of
@sec:complexity predicts the measured cost of these players closely: for
horizon three it gives 5934 positions per move against
6555 measured, and for horizon four
7680 against 7334.

![Internal Elo against positions evaluated per agent move (log scale) for every GNN player (E13). The depth family (charcoal) carries a weighted linear fit with its 95% bootstrap band and a step line through its horizons; other players are drawn in their group colour and marker. The step line shows the concavity the linear fit averages over: the second ply buys most of the gain and later plies little.](../figures/elo_scaling.png){#fig:elo-scaling}



---



# Sensitivity to search depth, beam width, and model assumptions {#sec:dimensions}

Which parts of the generative model and its planner does strength depend on?
E14 varies one dimension at a time around the declared model and rates every
variant on the scale of the pool: planning depth and beam width, the
sophistication of the plan, the weight of epistemic value and the composition
of pragmatic value.

## Planning-Depth and Beam-Width Grid (E14) {#sec:ratings-width}

The depth family narrows its beams as it deepens, so its per-ply gains mix
depth with width. E14 completes a horizon-by-beam grid and sweeps the other
dimensions of the model one at a time around the declared values. Each new
configuration played anchors from the pool under the same protocol,
736 new games over 46 pairings, and every rating
was refitted on the 1552 games of E12 and E14 together, so all
points share one scale. The joint fit moves E12's ratings slightly: horizon two
rates 924 here and 928 in E12 alone.

| Horizon | Beams | Elo | 95% interval | Positions per move |
|--------:|------:|----:|-------------:|-------------------:|
| 3 | 1 | 977 | 865–1102 | 2209 |
| 3 | 2 | 1047 | 936–1171 | 3592 |
| 3 | 4 | 995 | 927–1084 | 5994 |
| 3 | 8 | 854 | 728–990 | 9996 |
| 4 | 1 | 970 | 867–1092 | 3014 |
| 4 | 2 | 970 | 894–1072 | 7148 |
| 4 | 4 | 1003 | 881–1154 | 19334 |

: Internal Elo of every horizon-and-beam cell (agent and reply beams equal),
refitted jointly with E12, and the positions each evaluates per move. {#tbl:grid}

In the joint fit the depth sweep confirms diminishing returns. The second ply
gains 305 Elo [259,
360], 56 per
doubling of positions evaluated, and the third 72
[25, 125],
30 per doubling. The fourth gains nothing measurable at any width (@tbl:grid;
@fig:grid-contrasts). At equal beams, one more ply
changes the rating by -7
[-133, 119] with single
beams, -76 [-165,
14] with beams of two, and
8 [-99,
119] with beams of four, at
3.2 times the cost.

Width is not monotone. At horizon three, doubling single beams gains
70 [-51,
202], doubling again changes the rating by
-52 [-152,
43], and widening from four to eight changes it by
-141 [-266,
-42]; the widest beams rate above the narrower ones in
a fraction 0.00 of replicates. At horizon four, beams of
four gain 33 [-80,
148] over beams of two. One reading of the loss is
that a wider beam lets the plan average weaker continuations into its value:
the agent's own future choices are softened by its precision over them, and
wider reply beams spread probability over less likely replies. E14 does not
test this, because it varies that precision only at beams of two. The flat fourth ply has a classical counterpart in search pathology. On some game trees, deeper minimax search with an imperfect evaluation makes decisions worse [@nau1982investigation]. E14 measures no loss from depth, only no gain, and it isolates no mechanism for either the flat fourth ply or the costly wide beam. Both readings remain hypotheses.

Pooled over the 9 depth and width configurations, a line
gains 145 Elo per decade of positions evaluated
[124, 171], or
44 per doubling, with a weighted error of
56 Elo. A quadratic in log cost fits the curvature: its
coefficient is -64 [-96, -31]
and negative in a fraction 1.00 of replicates, so strength is
concave in log compute over this range (@fig:grid-cost-plane). The highest
rating in the grid belongs to horizon three with beams of two, at
1047 for 3592 positions per
move, against 1003 for 19334
at horizon four with beams of four. Across all 23 searching
configurations of the full-board model, the Elo-cost frontier runs from the
horizon-one agent through the metareasoning agent
(1043 for 2610
positions per move) to the horizon-three configurations with beams of two
(@fig:efficiency-frontier). Deciding when to search deeper buys nearly as much
as searching deeper everywhere, at a fraction of the cost. For board-game agents, compute spent on training trades off against compute spent on search at play time [@jones2021scaling]. The frontier here is the corresponding trade at play time alone, between depth, width and selective deepening. Over this range it favours a third ply with narrow beams, or a third ply bought only where it is expected to pay.

![The horizon-and-beam grid on the Elo-cost plane (E14), with every rating refitted jointly with E12: internal Elo against positions evaluated per move (log scale). Horizons are a light-to-charcoal ramp; horizon three (circles) and horizon four (squares) are each joined across widening beams, with beams labelled at each point; dotted lines join equal beams one ply apart; ringed points lie on the grid's Elo-cost frontier; the dashed curve is the pooled quadratic in log cost. Strength rises steeply to the second ply and flattens after; at horizon three the widest beams rate lowest.](../figures/grid_cost_plane.png){#fig:grid-cost-plane}

![Elo gained by one more ply at equal beams (charcoal) and by doubled beams at equal horizon (light grey), with 95% bootstrap intervals and the ratio of positions evaluated (E14). No added fourth ply separates from zero; widening the beams at horizon three from four to eight is the one contrast whose interval lies wholly below zero.](../figures/grid_contrasts.png){#fig:grid-contrasts}

![Every searching configuration of the full-board model on the Elo-cost plane (E14), coloured by group with 95% bootstrap intervals; configurations off the frontier are small and faded. The step line is the frontier of configurations that no other beats at equal or lower cost; the metareasoning agent and horizon three with narrow beams lie on it, while deeper or wider configurations to the right buy no more strength.](../figures/efficiency_frontier.png){#fig:efficiency-frontier}

## Candidate Compute–Rating Curves (E15) {#sec:scaling-form}

The strength-against-compute fit of @sec:ratings-compute assumes a straight
line in the logarithm of compute. E15 asks which law the measured ratings
actually support. It compares four candidates on the depth-and-width
configurations (horizons one and two and the grid, 9 points) and on
all 23 searching configurations of the full-board model. The
candidates are a line in $x = \log_{10} N$, where $N$ is positions evaluated
per move, a quadratic in $x$, a saturating power law
$E_\infty - A N^{-\alpha}$, and a logistic in $x$. Each is fitted by weighted
least squares, with every rating treated as Gaussian with its bootstrap
variance, and the laws are compared by small-sample Akaike information
[@akaike1974new; @hurvich1989regression] and by how often each is selected
when every law is refitted on every bootstrap replicate
(@tbl:scaling-laws; @fig:scaling-selection). The primary fit uses inverse
bootstrap variances. A sensitivity fit uses the estimated covariance
of ratings from the shared pool. The weights compare the stipulated
candidate curves and error models, and the bootstrap frequencies describe
the stability of that comparison across the archived resamples.

| Law | Akaike weight, depth and width | Selected, depth and width | Akaike weight, all configurations | Selected, all configurations |
|---|---:|---:|---:|---:|
| Line in $\log N$ | 0.16 | 25% | 0.00 | 0% |
| Quadratic in $\log N$ | 0.45 | 66% | 0.43 | 55% |
| Saturating power law | 0.37 | 9% | 0.28 | 8% |
| Logistic in $\log N$ | 0.02 | 0% | 0.29 | 37% |

: Four laws of internal Elo against search compute (E15): Akaike weights from
small-sample Akaike information and the share of bootstrap replicates in
which each law has the lowest value, on the depth-and-width configurations
and on every searching configuration. {#tbl:scaling-laws}

The quadratic has the largest primary Akaike weight on both sets, and the
straight line has the smallest weight once all configurations are included.
The fitted quadratic curvature is
-64 Elo per squared decade [-96, -31],
negative in every replicate, and its peak falls at 6349 positions
per move [2388, 135600], inside the observed costs
in 85% of replicates. Beyond the peak the quadratic
predicts decline, which these points cannot distinguish from the plateau of
the runner-up, the saturating power law. That law places the asymptote at
1001 [922, 1227] with exponent
0.52 [0.19, 2.06], and the
costliest configuration already realises 97% of its fitted
gain (@fig:scaling-forms).

The quadratic and the power law agree on the marginal value of compute
(@fig:marginal-returns). At the cost of the horizon-one agent a doubling of
positions evaluated is worth 92 Elo [69,
115] under the quadratic; at horizon two
29 [18, 41]; and at
horizon three 1 [-23, 27],
indistinguishable from nothing. The power law gives 137,
20 and 8 at the same costs. The observed depth
steps sit on these curves: from horizon one to two the measured gain is
56 Elo per doubling against 60 and
60 fitted, and from two to three 32
against 15 and 13, a larger value than
either law predicts but with an interval wide enough to include both. Under
the power law, ninety per cent of the attainable gain is reached at
2273 positions per move [82, 4.3e+06];
the upper part of that interval lies beyond the costliest configuration in
19% of replicates and is an extrapolation.

These fits rest on few points whose ratings are correlated through the shared
pool, and no configuration costs between the horizon-one and horizon-two
agents, which is where the laws disagree most: the logistic places its whole
rise in that gap. Configurations in that range, and cheaper ones with learned
evaluations, would tell the laws apart.

```{=latex}
\clearpage
```

![Four laws of internal Elo against positions evaluated per move (log scale), fitted to the depth-and-width configurations (top row) and to every searching configuration (bottom row) (E15). Points are ratings with 95% intervals (charcoal: the depth family; grey squares: other configurations); each panel's law is drawn with its 95% bootstrap band and the other laws in light grey; dotted lines mark ninety per cent of a saturating law's fitted gain, and shaded margins lie beyond the observed costs. Each panel reports the law's Akaike weight and the share of replicates selecting it.](../figures/scaling_forms.png){#fig:scaling-forms}

![Marginal value of compute: Elo per doubling of positions evaluated against positions evaluated per move, for each fitted law with its 95% bootstrap band, on the depth-and-width configurations (a) and every searching configuration (b) (E15). Diamonds are the measured depth steps from E14 with their intervals. The quadratic and power laws agree that a doubling is worth tens of Elo at the cost of one ply and close to nothing at the cost of three; the logistic concentrates all of its gain in the cost gap between one and two plies.](../figures/marginal_returns.png){#fig:marginal-returns}

![Model selection among the four laws on the depth-and-width configurations (a) and every searching configuration (b) (E15): Akaike weights with independent and full-covariance noise models, and the share of bootstrap replicates in which each law has the lowest small-sample Akaike information. The quadratic leads on every measure; the straight line loses all support once every configuration is included.](../figures/scaling_selection.png){#fig:scaling-selection}

## Future-Choice Precision and Objective Weighting (E14) {#sec:ratings-dimensions}

The remaining dimensions concern how the plan is scored rather than how far it
looks (@tbl:dimensions; @tbl:sweeps; @fig:dimension-sweeps). Sophisticated planning
[@friston2021sophisticated] evaluates the agent's own future choices as
choices: at each of them the plan expects the agent to pick moves in
proportion to the softmax of their negative expected free energy, with a
declared precision. Setting that precision to zero, so that the agent expects
to choose uniformly among its candidate moves, changes the rating by
-104 Elo
[-232,
21], and the non-sophisticated
variant rates higher in a fraction
0.04 of replicates. Raising the
precision above its declared value changes nothing measurable. Holding the
opponent-type belief fixed inside the plan, rather than carrying the updates
that hypothetical replies would cause, changes the rating by
-28
[-120,
66], which this pool
cannot distinguish from zero.

The epistemic term has no reliable effect on strength at any weight. With the
information gain about the opponent's type weighted from zero to
64 times its declared value, the best
weight (16) rates
57
[-27,
145] above the declared model, and
the largest weight changes it by only -13
[-104,
84]. This matches the probing
experiment: the information gain is small next to the pragmatic differences
between moves, so it mostly breaks near-ties, and against the GNN anchors that
make up much of the pool, which behave like none of the declared types,
information about type is likely worth little. This reading has a formal counterpart. Information-based objectives assume that the hypothesis space contains the truth [@mackay1992information], and most anchors lie outside it. The pragmatic
composition behaves similarly. The declared evaluation preference rates lowest
of the four slopes, and a steeper slope rates
57 [-30,
153] higher, a difference the
pool does not resolve. Some configurations rate identically because they
scored the same totals against each anchor, not because they played the same
games; with one game per opening and colour, a pairing's score moves in steps
of half a point out of sixteen.

| Dimension | Declared | Best | Best minus worst | P(> 0) |
|---|---:|---:|---:|---:|
| Planning depth (plies) | 2 | 3 | 376 [327, 440] | 1.00 |
| Epistemic weight | 1 | 16 | 93 [-15, 211] | 0.95 |
| Evaluation preference (per pawn) | 0.3 | 1 | 57 [-30, 153] | 0.90 |
| Future-choice precision | 16 | 16 | 104 [-21, 232] | 0.95 |
| Anticipated belief updates | updated | updated | 28 [-66, 120] | 0.74 |

: Sensitivity of internal Elo to each model dimension, moved one at a time
around the declared model: the declared and best values, and the Elo
difference between the best and worst swept values with its 95% bootstrap
interval and the share of replicates in which it is positive. {#tbl:dimensions}

| Dimension | Value | Elo | Against declared | P(better) |
|---|---:|---:|---:|---:|
| Epistemic weight | 0 | 921 | -2 [-111, 108] | 0.47 |
| | 4 | 888 | -36 [-118, 43] | 0.19 |
| | 16 | 981 | 57 [-27, 145] | 0.91 |
| | 64 | 910 | -13 [-104, 84] | 0.40 |
| Evaluation preference | 0 | 957 | 33 [-57, 130] | 0.76 |
| | 1 | 981 | 57 [-30, 153] | 0.90 |
| | 3 | 981 | 57 [-29, 146] | 0.91 |
| Future-choice precision | 0 | 942 | -104 [-232, 21] | 0.04 |
| | 64 | 1047 | 0 [-130, 130] | 0.49 |
| Beliefs held fixed | — | 942 | -28 [-120, 66] | 0.26 |

: Every swept value against the declared model of its dimension: internal Elo,
the difference from the declared configuration with its 95% bootstrap
interval, and the share of replicates in which it rates higher. {#tbl:sweeps}

Ranked by the gap between their best and worst values, the dimensions order as
planning depth (376 Elo [327,
440]), sophistication
(104), epistemic weight
(93), pragmatic composition
(57) and anticipated belief updates
(28) (@fig:dimension-sensitivity). Only
depth's interval excludes zero. In this family, strength is bought by looking
ahead and, less certainly, by planning one's own future choices as choices; how much
the plan values information about the opponent, or how its pragmatic value is
composed, barely matters against this pool.

![Internal Elo along each swept dimension of the generative model (E14), on one shared Elo axis so that effect sizes compare directly: (a) planning depth, (b) the weight of the opponent-type information gain, (c) the slope of the evaluation preference, (d) the precision over the agent's own future choices and (e) whether the plan anticipates its belief updates. Geometric sweeps use log-spaced axes with zero placed one step to the left; open markers are the declared values and lines 95% bootstrap intervals. Only depth moves strength by more than the intervals.](../figures/dimension_sweeps.png){#fig:dimension-sweeps}

![Sensitivity of internal Elo to each model dimension (E14): the difference between the best and worst swept value (light bar and dot) with the 95% bootstrap interval of that one contrast (line), in each dimension's colour. Only planning depth's interval excludes zero; the others are consistent with no effect against this pool.](../figures/dimension_sensitivity.png){#fig:dimension-sensitivity}

## Planning-depth interactions with objective settings (E16) {#sec:interactions}

E14 moved one dimension at a time around the declared horizon-two model, so it
cannot say whether a setting that does nothing at two plies matters at three.
E16 crosses planning horizons one to three with the epistemic weight
$\omega \in \{0, 1, 16\}$ and the evaluation-preference slope
$\lambda \in \{0, 0.3, 3\}$ (beams of four), and horizons three and four with
the precision over the agent's own future choices $\gamma \in \{0, 16\}$
(beams of two). The new cells played 432 games over
27 pairings under E12's protocol. The epistemic
cells also met the materialist and positional typed opponents, against which
information about type is worth most. All ratings were refitted jointly on
E12, E14 and E16 (1,984 games), so the declared
players' values differ slightly from those above.

Before the new E16 games, a decision check asked whether each setting can change a
choice at each depth, on 600 positions from
E12's games (60 at the deeper horizons).
The checks support three predictions about these planners.

- At horizon one the epistemic weight is inert.
  The opponent's reply lies outside a one-ply plan, so there is no
  information gain to weight.
- The evaluation slope is order-preserving at horizon one
  on the checked positions under the stated numerical tie rule. One-ply
  $G$ falls monotonically with the leaf evaluation for any non-negative
  slope. The tested slope changed 1 of
  600 choices.
- The precision $\gamma$ is inert below
  horizon three, where the plan holds no future choice of the agent's own.

Within the crossed design, the inert and order-preserving cells inherit the
declared player's rating without playing games. The resulting horizon-one
contrasts are zero under this design rule. The two-planner decision check
tests selected positions under the recorded numerical tie tolerance. The checks of $\gamma$ below
horizon three test a premise outside that design. At greater depths the
settings can change decisions. Dropping the evaluation preference changes
11 of 60
horizon-three choices, and $\gamma = 0$ changes
21 at horizon three and
17 at horizon four.

The contrasts for the played settings remain imprecise
(@fig:interaction-grid). For a setting pair $(a,b)$ at horizon $h$, the
simple effect is $\Delta_h=R(h,a)-R(h,b)$ in internal Elo. The
effect of $\omega = 16$ over $\omega = 0$ is
53 [-68,
177] Elo at horizon two and
-15 [-142,
116] at horizon three. The effect of
$\lambda = 3$ over $\lambda = 0$ is 24
[-93, 140]
and -8 [-146,
123]. How these effects change between
depths is the difference in differences $\Delta_{h_2}-\Delta_{h_1}$.
The archived pointwise interval includes zero for every case
(@fig:interaction-contrasts). For $\omega$ from horizon two to three it is
-68 [-246,
109], and for $\lambda$ it is
-32 [-221,
142].

An additive description fits the epistemic and evaluation-slope grids within
the measured uncertainty. Depth carries
99% and 100% of
the between-cell variance. The interaction carries
0.8% and 0.3%, less
than the 1.5% that rating noise alone would
produce, and Wald tests of additivity give $p$ = 0.74 and
0.81. The lines of @fig:interaction-lines are parallel
within their intervals. The second ply is worth between
311 and 372
Elo at every setting, each interval excluding zero.

Sophistication shows the same pattern with wider intervals. Expecting to
choose one's own future moves uniformly ($\gamma = 0$) costs
104 [-14, 218] Elo at
horizon three, where the declared precision rates higher in a fraction
0.95 of replicates. It costs 2
[-117, 124] at horizon four. The
difference between the two depths is -103
[-267, 65],
consistent with no interaction (interval includes zero).

The archived contrasts span several hundred Elo in many cases. A
nonzero interaction of practical size remains compatible with the data, and
an equivalence claim would require a justified margin and a design that could
resolve it [@lakens2017equivalence]. Depth accounts for most between-cell
variance over the tested settings and their inherited cells.

As an exploratory family-wise check we recompute the contrasts with the
archived joint rating draws kept aligned. Each draw supplies a maximum
absolute standardized deviation across the displayed contrasts. Its
quantile gives a common multiplier of 2.736 for the
simultaneous intervals (@sec:supp-formalism-contrasts). For the
future-choice precision contrast between horizons three and four, the
pointwise interval above becomes
[-336.1, 130.9] internal Elo.
The simultaneous intervals also all include zero. This comparison
accounts for the recorded family of contrasts and retains the
fixed opening schedule and rating fit of the original bootstrap.

![Internal Elo (random mover = 0) of every planning-horizon by setting cell (E16) for (a) the epistemic weight $\omega$ and (b) the evaluation-preference slope $\lambda$ at beams of four, and (c) the precision $\gamma$ over the agent's own future choices at beams of two, with 95% bootstrap intervals on one colour scale. Declared settings are in bold. Hatched cells inherit the declared player's rating under the sampled decision checks and numerical tie rule. Ratings come from a joint fit of E12, E14 and E16 and are internal to the pool.](../figures/interaction_grid.png){#fig:interaction-grid}

![Interaction plots (E16). Internal Elo against planning horizon, one line per setting of each dimension, with 95% bootstrap intervals. Hollow markers denote cells that inherit the declared player's rating. Parallel lines represent additivity, and the contrasts in @fig:interaction-contrasts quantify the uncertainty about departures from this pattern. Depth explains 99% ($\omega$) and 100% ($\lambda$) of the between-cell variance.](../figures/interaction_lines.png){#fig:interaction-lines}

![Planning-depth interactions (E16). Each point gives the change in the high-minus-low setting contrast between two horizons, in internal Elo. Shorter lines show the archived pointwise 95% bootstrap intervals. Wider lines show exploratory simultaneous 95% intervals across the displayed family from aligned rating draws. Filled markers compare adjacent horizons and hollow markers compare horizons one and three. Inherited cells enter the contrasts under the decision-check rule. Every interval includes zero.](../figures/interaction_contrasts.png){#fig:interaction-contrasts}

## Relation to prior work on depth and strength {#sec:dimensions-prior}

Thompson's self-play matches between versions of Belle one ply apart gained
roughly two hundred and fifty rating points per ply at depths of three to
eight plies, with no significant diminishing returns [@thompson1982strength].
Best-move changes showed no conclusive decline up to fourteen plies
[@heinz1998darkthought]. Diminishing returns appeared later, at the ninety-five
per cent confidence level, in self-play at depths of five to twelve plies
[@heinz2001selfplay]. Agents trained with search on board games gain Elo
roughly linearly in the logarithm of compute until they saturate
[@jones2021scaling], in the manner of compute scaling laws elsewhere
[@kaplan2020scaling]. The concave law of E14 has the shape that diminishing
returns predict, but only the form of these relations carries over.

Human expertise offers a different comparison. A top grandmaster's rated
skill fell only slightly when simultaneous play left little time for
look-ahead, which points to recognition of familiar patterns as the larger
part of human skill [@gobet1996roles; @chase1973perception]. Model-based
estimates of planning depth in a board game nonetheless increase with
expertise [@vanopheusden2023expertise]. These agents have no learned
patterns beyond their declared features, so their strength would be
expected to respond to depth more than to the other dimensions E14 varies,
as it does.

These
agents plan one to four plies with beams, evaluate seven declared features,
and are rated in a pool whose weakest members move at random, so the size of
any gain here describes this model and pool, not chess programs in general.

## Limits of the internal rating sweep {#sec:dimensions-limits}

The ratings are internal; the cognition, ablation and E14 players met only
two to four anchors each; many games were decided by adjudication
(262 in E12, 292 in E14 and
108 in E16); E14 moves one dimension at a time, and E16 crosses
three dimensions with depth but cannot resolve interactions smaller than its
wide intervals, nor interactions between two non-depth dimensions; and two deterministic
agents play one game per opening and colour, so intervals describe variation
over the opening suite rather than over repeated play.



---



# Evidence across the chess experiments and model families {#sec:results}

This map connects model claims to their evidence. Exact enumeration and
differential rule checks establish properties of an implementation.
Seeded synthetic experiments test declared likelihoods and objectives
under controlled assumptions. Pool-level comparisons measure rating,
search cost, or score under the recorded schedule. Each row states which
kind of conclusion its evidence supports. Measured tokens draw from the
experiment or archived-analysis receipt; the principal receipt is
`output/results.json`, which records for each experiment the command,
commit, interpreter, NumPy version, platform, date and wall time;
`docs/results.md` renders it in full. The runs are small and seeded.

| Key | Question | Model | Section | Measured |
|----|------------------------|--------|-------|-----------------------------|
| V | Are the rules correct? | oracle | @sec:oracle | 0 mismatches in 74,843 plies; 20 perft checks |
| M | Do the documents parse and conform? | all | @sec:gnn | 14 models conform |
| E1 | Does exact EFE reach the solved values? | M0 | @sec:hexapawn | black wins 500 of 500 against perfect play |
| E1m | Can the planning recursion run under separately specified Gardner rules? | M1 | @sec:learning | 10 of 10 against random |
| TB | Are the tablebases right? | M2–M4 | @sec:endgames | longest mates 10 (KQK) and 16 (KRK) |
| E2 | KPK result class against the table | M2 | @sec:endgames | 2,000 of 2,000 agree |
| E3 | Mate and regret under (mis)specified defenders | M3, M4 | @sec:endgames | KRK 500 vs 70 of 500 |
| A1 | Which risk objective converts a won position? | M5+M6 | @sec:fullboard-objective | KL 3, cost 4, declared 4 of 4 |
| E5 | Is the opponent's type identified? | M6 | @sec:fullboard-results | tactician mode correct in 8 of 8 |
| B | Legal, sane play against baselines | M5+M6 | @sec:fullboard-results | 0 illegal in 652 plies |
| E4 | When is deeper search worth it? | M7 | @sec:cognition | deep queried on 30% of positions |
| E7 | Does a plan level change play? | M8 | @sec:cognition | 7 plan switches; same results as flat |
| E11 | Can the agent model a copy of itself? | M11 | @sec:cognition | 0.56 posterior on mirror |
| E6 | Does the epistemic term change play? | M6 | @sec:cognition | changed 3.1% of 163 choices |
| E17 | Does probing pay when types are hard to tell apart? | M6 | @sec:probing-distinguishability | strongest-weight posterior benefit 0.065 at the declared types, declining as they converge (slope -0.0672) |
| E8 | Can belief-driven attempts find a blind king? | M9 | @sec:hidden | 19 vs 2 mates of 30 without information gain |
| E9 | Do the rules decode noisy perception? | M10 | @sec:hidden | 91.4% vs 62.1% at noise 0.4 |
| E10 | Can precision be recovered for labelled synthetic types? | M12 | @sec:learning | ECE 0.018 after fifteen replies under the generating model |
| C1 | What do the models and the planner cost? | all | @sec:complexity | full board 10^75.9^ states; 16611 evaluations per move at horizon 4 |
| E12 | How strong is each agent within the pool? | M5–M12 | @sec:ratings-pool | horizon two 928, metareasoning 1049 internal Elo |
| E13 | How does strength scale with compute? | M5+M6 | @sec:ratings-compute | 45 Elo per doubling; the third ply gains 23 |
| E14 | Which model dimensions move strength? | M5+M6 | @sec:ratings-dimensions | depth 376 Elo; concave in log cost (-64); epistemic weight 93 [-15, 211] |
| E15 | Which tested curve best describes internal ratings over observed costs? | M5+M6 | @sec:scaling-form | quadratic in log cost preferred (Akaike weight 0.45); its fitted change per doubling near three plies is 1 Elo |
| E16 | Do the dimensions interact with depth? | M5+M6 | @sec:interactions | no interaction detected: depth carries 99% of the variance; additivity $p$ = 0.74 ($\omega$), 0.81 ($\lambda$) |

: Experiments, the question each answers, and where it is reported.
{#tbl:evidence}

Across these experiments, win counts describe play against the recorded
opponents. The seeded schedules support reproducibility and controlled
comparisons within the evaluated settings. Declarations record modelling
assumptions, while the M7 calibration and synthetic recovery studies
identify where values are estimated from data.



---



# What the recorded comparisons support and leave open {#sec:discussion}

## What GNN conformance establishes {#sec:disc-conformance}

A passing check identifies a well-formed declaration under the pinned
parser and tests specified correspondences with its implementation.
Enumeration, differential validation, and model fit ask different
questions. Hexapawn and the tablebases provide solved reference values.
The full-board differential runs test rules and notation on sampled
positions. Predictive fit depends on the likelihoods assigned to real
observations. Here the full-board types, their precisions, and most
preference scales are authored assumptions. The synthetic learning study
and the calibrated M7 likelihood illustrate which parameters can be
estimated and what separate evidence that requires.

## Uncertainty in a fully observed game {#sec:disc-uncertainty}

The identity observation channel reveals the current board. Predictions
about future boards still depend on which replies an opponent may choose.
The agent uses the posterior over a stationary opponent type to represent
one source of that uncertainty. Its heuristic outcome forecast and
bounded search also have finite evaluative resolution. The noisy-reading
and Kriegspiel models move uncertainty into the current board itself, by
changing the observation likelihood or introducing an explicitly hidden
piece. This makes it possible to study information about a current state
and information about a policy within a shared modelling language.

## How the objective changes costs and information gain {#sec:disc-objective}

The ablation in @sec:fullboard-objective documents two behaviours of the
chosen win/draw/loss forecast and preferences. Soft outcome preferences
can make a higher-entropy forecast cheaper under KL, and sharp forecasts
can make the objective insensitive to meaningful position differences.
The executable agent instead uses expected outcome and evaluation
preference costs with a separate term for information about the type.
The choice is supported here by explicit ablations of those models.

Common control-as-inference formulations use a trajectory or action entropy
term [@levine2018reinforcement]. The entropy at issue in this ablation is
over predicted outcomes. The expected, generalised, and constrained Bethe
free energies also differ in where preferences and information terms are
introduced [@parr2019generalised; @vandelaar2022active]. The identity in
@eq:modal-risk-identity states the matched-channel identity behind one standard interpretation.
The square channel and WDL forecast are separate diagnostics in this agent,
which is why the paper treats their combination as a modelling choice.

## Relation to planning as inference and opponent modelling {#sec:disc-related}

The full-board agent combines pieces that already exist separately:
planning as inference [@botvinick2012planning; @kappen2012optimal],
tree-bounded sophisticated inference [@fountas2020deep;
@champion2022branching], opponent-model search [@iida1993potential;
@carmel1998pruning] and Bayesian inference over opponent types
[@southey2005bayes; @albrecht2018autonomous]. What is new is the
specification and its testable link to implementations. The expected scores,
type forecasts, and search traces then provide separate ways to check what a
change to a declared component does.

## Planning and information in the recorded comparisons {#sec:disc-strength}

The second ply produced the largest estimated gain along the tested depth
sequence. Later comparisons also vary beam width, which matters because a
configuration can search one more ply while narrowing the set of moves and
replies that reach that ply. The equal-width grid helps separate those
choices (@sec:ratings-width). Selective look-ahead attained a high fitted
rating for relatively few feature calls in the studied pool. The observed
curve across tested configurations is consistent with diminishing returns
over this cost range. It leaves the long-run shape open.

The future-choice precision comparisons permit effects in either direction
at the tested horizons. The crossed E16 design detects no interaction
among the reported contrasts, and the intervals admit practically
meaningful changes. The matched games in @sec:probing-distinguishability
answer a separate question. In matched E17 games the strongest weight improved the posterior at
the declared types, and its fitted posterior gain declined with
convergence. The archived Brier and log-loss contrasts provide a second
description of forecast performance. Stable identification and game
score remain distinct outcomes, and their contrasts are inconclusive.
The study in @sec:hidden reports a different case in which information
about a hidden current state improves progress toward mate under a
deterministic referee.

Two literatures frame the result. In game search, more depth is not
automatically better [@nau1982investigation], and the value of a ply
depends on the evaluation it extends. Here that evaluation is a handful of
declared features, so look-ahead is the agent's only way to see
consequences the features do not encode. In human chess, strength rests
more on recognising patterns than on looking further ahead
[@chase1973perception; @gobet1996roles], although estimated planning depth
does grow with expertise in other board games [@vanopheusden2023expertise].
How the strength of an agent with a learned evaluation would depend on
depth is a question this pool cannot answer. The epistemic result has a
similar boundary. A posterior can concentrate within a misspecified
family [@berk1966limiting]. Adaptive play also governs which situations
generate replies, so the learned type is conditional on the evidence the
agent sees and on the likelihoods it can represent. The E17 comparison
directly studies matched types. Transfer of calibrated beliefs to
unmodelled opponents remains an empirical question.

## Limits of each scientific claim {#sec:disc-limitations}

- **Rules and portability.** Differential play covers sampled orthodox
  positions. The cheaper reply-leaf mate test can miss stalemate.
  Gardner exercises reuse of the recursion under separately specified
  rules. Chess960 castling and several variants remain outside this
  implementation.
- **Forecasts and identification.** E10 uses synthetic data and has
  observed undercoverage in precision recovery. E17 models the same
  likelihood family in its agent and sampler, limits the true types to
  the typed subset, and measures convergence along a single weight
  shrinkage axis. Camera errors in E9 follow a synthetic square channel.
- **Rating and compute.** The pool uses simple baselines, fixed openings,
  selected anchors, and material adjudication. Its fitted order and
  intervals concern those conditions. Feature calls count one part of
  search effort. Measured time includes implementation and hardware
  effects, and the cost models describe the sampled regime.
- **Reproduction.** Source gates and locked render receipts record the
  checks on the submitted configuration. Reusing the archived games
  preserves the observed outcomes and exposes the dependence of
  exploratory analyses on the retained sample.



---



# Reproducing the figures and tracing their experimental provenance {#sec:reproducibility}

## Commands for rebuilding the evidence and figures {#sec:repro-commands}

The recorded commands cover executable models, games, derived summaries,
and the final figures. The first five entries below distinguish validation,
scientific execution, and re-analysis of the existing archive.

| Artifact | Command |
|---|---|
| Environment | `uv sync --locked` with the recorded Linux Python and uv versions |
| Repository gate | `./run.sh all` (lint, strict types, docs, tests, GNN conformance, manuscript) |
| GNN conformance | `./run.sh gnn` (importer reader, drift guard, cross-boundary validator) |
| Experiments | `uv run --locked --no-sync python scripts/run_experiments.py` |
| Archived comparisons | `uv run --locked --no-sync python scripts/archived_analysis.py` reads the retained games and rating draws |
| Figures | `uv run --locked --no-sync python scripts/make_figures.py` |
| Hydration bindings | `uv run --locked --no-sync python scripts/manuscript/bind_tokens.py` |
| This document | `scripts/manuscript/render.py` against `docxology/template` at the locked commit |
| Model explorer | `uv run --locked --no-sync python scripts/explorer/build_models.py` (`output/web/model_explorer.html`) |
| Game and tournament explorers | `scripts/explorer/build.py`, `scripts/explorer/build_tournament.py` |

Three offline pages accompany the paper. The model explorer shows packaged
factor graphs, variables and connections, along with interactive heatmaps
for available tensor values. It complements the listings and summaries in
Supplement S3 (@sec:supp-matrices). The game explorer
replays seeded games with each move's expected-free-energy decomposition, and
the tournament explorer replays every rated game behind @sec:ratings.

## Provenance of receipts, model pins, and derived results {#sec:repro-provenance}

The experiment receipt `output/results.json` records, for each experiment, the
command, the source commit, the Python and NumPy versions, the platform, the
date and the wall time. The separate `output/archived_analysis.json` records
the input hashes and method for the E16 simultaneous contrasts and the
E17 paired forecast analysis. This path uses archived posterior
observations and aligned rating draws. The cover has its own
`../figures/cover_receipt.json`, which records one seeded E5 opening and
its conditional forecast. The E5 experiment receipt summarizes opponent-type
identification across its synthetic games. Measurements in the prose use
hydration tokens whose bindings name the source receipt, JSON pointer, and
receipt SHA-256. The render refuses a moved receipt or an unbound token.
The GNN parser is
pinned by release, commit and parser-file digests; the models are pinned by
SHA-256 in a manifest; and the full-board model records the digest of the
rules-oracle sources it was generated against.



---



# What the executable chess models establish about inference and play {#sec:conclusion}

Chess can be specified as a family of auditable generative models. The
declarations connect rule state, opponent likelihoods, preference costs,
and search decisions, and record where each implementation uses a
tablebase, an oracle, or a bounded approximation. Solved endgames and
differential checks provide implementation evidence. The move traces and
ablation provide evidence about the stated objective, including when
predicted outcome entropy and terminal preference costs lead to different
choices.

Within the fixed rating pool, the largest measured gain along the tested
depth sequence came from the second ply. Selective look-ahead and the
depth-by-width grid show how the sampled configurations trade feature
evaluations for internal rating. The sampled interaction contrasts remain
imprecise. In matched synthetic E17 games, the strongest epistemic weight
had its largest posterior gain at the declared types. The fitted decline
with type convergence and the archived forecast scores characterize what
the agent learned, alongside inconclusive score contrasts. E8 supplies
separate evidence that information can aid play when the hidden variable
is a king's square and the referee supplies informative observations.

The model catalogue, tensor figures and listings, code, and receipts
make these claims inspectable. Extending the predictive claims would
require observations from opponents outside the declared sampler family.
Extending the rating and compute claims would require a broader schedule
and a measure of search effort matched to the comparison being made.



---



<!-- Generated by scripts/manuscript/build_supplements.py; do not edit by hand. -->

# Supplement S1: Catalogue of packaged chess models {#sec:supp-models}

Every packaged GNN document, parsed by generalized-notation-notation 6.0.0 @ `574a43ed2567`. Hidden factors are
summarised as count×cardinality (a symbolic cardinality such as
`num_legal_moves` is resolved at run time by the rules oracle). Digests are the
first twelve hexadecimal digits of each document's SHA-256 in the package
manifest.

| Model | Family | Tier | Hidden factors | Controls | Inline tensors | Edges | SHA-256 |
|------------------|------------------|--------|--------------|-----------------|------:|----:|-------------|
| `hexapawn_m0_black` | M0 | T-A | 1×40 | 4 | 7 | 13 | `c3f0511c1e6d` |
| `hexapawn_m0_white` | M0 | T-A | 1×36 | 4 | 7 | 13 | `bcf20785a313` |
| `minichess_gardner_m1` | M1 | T-C | 25×13, 1×2, 1×11, 1×4, 1×3 | num_legal_moves | 16 | 213 | `902f61ab7e8f` |
| `perception_m10` | M10 | T-C | 64×13, 1×2, 1×16, 1×9, 1×11, 1×4, 1×3 | num_legal_moves | 18 | 500 | `fe8991f4352c` |
| `multiagent_m11` | M11 | T-C | 64×13, 1×2, 1×16, 1×9, 1×11, 1×5, 1×3 | num_legal_moves | 18 | 500 | `c47fb2e2bcb3` |
| `learning_m12` | M12 | T-A | 1×4 | num_legal_moves | 5 | 10 | `b11924866333` |
| `endgame_kpk_m2` | M2 | T-B+T-C | 1×81665 | 12 | 3 | 13 | `74546ea2754f` |
| `endgame_krk_m3` | M3 | T-B+T-C | 1×21962 | 22 | 3 | 13 | `4ba51d9ed17f` |
| `endgame_kqk_m4` | M4 | T-B+T-C | 1×18084 | 35 | 3 | 13 | `9d1b66c514de` |
| `full_board_m5` | M5+M6 | T-C | 64×13, 1×2, 1×16, 1×9, 1×11, 1×4, 1×3 | num_legal_moves | 18 | 500 | `4360ec6cb25e` |
| `eval_uncertainty_m7` | M7 | T-A | 1×4 | 2 | 7 | 17 | `a141c8445985` |
| `hierarchical_m8` | M8 | T-A | 2×4 | 4 | 14 | 23 | `f6404bb01ac6` |
| `kriegspiel_krk_m9` | M9 | T-C | 2×64, 1×65 | num_attempts | 7 | 38 | `dc4f720b1574` |
| `strategic_regime` | strategic_exemplar | T-A | 1×3 | 1 | 5 | 11 | `1876194e979a` |



---



<!-- Generated by scripts/manuscript/build_supplements.py; do not edit by hand. -->

# Supplement S2: Experiment commands and execution provenance {#sec:supp-provenance}

Each experiment in the receipt `output/results.json`, with the source commit,
date, wall time in seconds and interpreter it was measured with. The command
for every entry is `scripts/run_experiments.py` (with `--only` naming the
experiment when it was run alone).

| Key | Experiment | Commit | Date | Seconds | Environment |
|---|---|---|---|---:|---|
| V | Rules-oracle validation | `9a5fb6e4a031` | 2026-12-09 | 17.5 | Python 3.14.10, NumPy 2.5.5 |
| M | GNN model inventory | `9a5fb6e4a031` | 2026-12-09 | 4.8 | Python 3.14.10, NumPy 2.5.5 |
| C1 | Computational complexity (GNN estimator, exact sizes, chess) | `9a5fb6e4a031` | 2026-12-09 | 89.0 | Python 3.14.10, NumPy 2.5.5 |
| E1 | Hexapawn exact agents (M0) | `9a5fb6e4a031` | 2026-12-09 | 0.1 | Python 3.14.10, NumPy 2.5.5 |
| E1m | Gardner minichess agent (M1) | `9a5fb6e4a031` | 2026-12-09 | 2.1 | Python 3.14.10, NumPy 2.5.5 |
| TB | Endgame tablebases (packaged sidecars) | `9a5fb6e4a031` | 2026-12-09 | 0.0 | Python 3.14.10, NumPy 2.5.5 |
| E2 | KPK result class against the tablebase (M2) | `9a5fb6e4a031` | 2026-12-09 | 5.6 | Python 3.14.10, NumPy 2.5.5 |
| E3 | KRK and KQK moves-to-mate regret (M3, M4) | `9a5fb6e4a031` | 2026-12-09 | 9.4 | Python 3.14.10, NumPy 2.5.5 |
| E4 | Metareasoning: when to search deeper (M7) | `9a5fb6e4a031` | 2026-12-09 | 88.0 | Python 3.14.10, NumPy 2.5.5 |
| E5 | Opponent-type identification (M6) | `9a5fb6e4a031` | 2026-12-09 | 70.9 | Python 3.14.10, NumPy 2.5.5 |
| A1 | Objective ablation: KL risk vs expected cost | `9a5fb6e4a031` | 2026-12-09 | 3.1 | Python 3.14.10, NumPy 2.5.5 |
| E6 | Probing moves: the epistemic term (M6) | `9a5fb6e4a031` | 2026-12-09 | 41.1 | Python 3.14.10, NumPy 2.5.5 |
| E7 | Hierarchy ablation: flat vs M8 | `9a5fb6e4a031` | 2026-12-09 | 28.6 | Python 3.14.10, NumPy 2.5.5 |
| E8 | Blind KRK Kriegspiel (M9) | `9a5fb6e4a031` | 2026-12-09 | 17.7 | Python 3.14.10, NumPy 2.5.5 |
| E9 | Perception: noisy board readings (M10) | `9a5fb6e4a031` | 2026-12-09 | 4.7 | Python 3.14.10, NumPy 2.5.5 |
| E10 | Learning from games (M12) | `9a5fb6e4a031` | 2026-12-09 | 38.8 | Python 3.14.10, NumPy 2.5.5 |
| E11 | Theory of mind in self-play (M11) | `9a5fb6e4a031` | 2026-12-09 | 36.2 | Python 3.14.10, NumPy 2.5.5 |
| E12 | Rated tournament (internal Elo) | `9a5fb6e4a031` | 2026-12-09 | 2103.7 | Python 3.14.10, NumPy 2.5.5 |
| E13 | Scaling of internal Elo with compute | `9a5fb6e4a031` | 2026-12-09 | 0.2 | Python 3.14.10, NumPy 2.5.5 |
| E14 | Strength across generative-model dimensions | `9a5fb6e4a031` | 2026-12-09 | 4.1 | Python 3.14.10, NumPy 2.5.5 |
| E15 | Functional form of strength scaling | `9a5fb6e4a031` | 2026-12-09 | 3.1 | Python 3.14.10, NumPy 2.5.5 |
| E16 | Interactions of model dimensions with planning depth | `9a5fb6e4a031` | 2026-12-09 | 124.4 | Python 3.14.10, NumPy 2.5.5 |
| E17 | Probing against hard-to-distinguish opponent types | `9a5fb6e4a031` | 2026-12-09 | 9.3 | Python 3.14.10, NumPy 2.5.5 |
| B | Baselines (model-only track) | `9a5fb6e4a031` | 2026-12-09 | 27.7 | Python 3.14.10, NumPy 2.5.5 |



---



<!-- Generated by scripts/manuscript/build_supplements.py; do not edit by hand. -->

# Supplement S3: Declared model tensors and visualizations {#sec:supp-matrices}

This supplement inventories the tensors declared by each packaged GNN document.
Each tensor is drawn from its available values, summarized from a sidecar, or
listed with its on-demand representation. This gives a map of the likelihoods,
transitions, preferences, priors, habits and precisions used by the agents in
the main text. The inventory is counted in @tbl:supp-matrices. Conventions are
shared across figures: probability tensors (likelihoods, transitions, priors,
habits) use one sequential scale fixed at zero to one, so colours compare across
panels and models; preferences, weights and other signed tensors use a diverging
scale centred at zero; short vectors and small matrices print their values. A
three-way tensor is read in the document's declared order as next state by
previous state by slice, and each slice (an action or a conditioning factor) is
drawn as its own panel.

Two kinds of tensor are not drawn as values. The endgame transitions are
replaced by a digest-pinned tablebase sidecar, so their panels summarise that
table: moves to mate and share won by piece placement, and how often each
legal-move slot is legal. Tensors that the rules oracle defines, or whose shape
depends on the number of legal moves in a position, have no fixed values and are
listed beneath their figure. The Kriegspiel tensors that are recomputed from the
observed king and rook squares at every step are drawn at one stated position,
Kb8 Rg1 (FEN `1K2k3/8/8/8/8/8/8/6R1 w - - 0 1`, the start of E8's first game,
seed 2000), and their panels are titled with it.

| Model | Family | Declared | Drawn | Summarised | Listed | Figures |
|-----------------------|-----------------|--------:|------:|----------:|------:|------------------|
| `hexapawn_m0_black` | M0 | 7 | 7 | 0 | 0 | @fig:matrices-hexapawn-m0-black |
| `hexapawn_m0_white` | M0 | 7 | 7 | 0 | 0 | @fig:matrices-hexapawn-m0-white |
| `minichess_gardner_m1` | M1 | 20 | 16 | 0 | 4 | @fig:matrices-minichess-gardner-m1 |
| `endgame_kpk_m2` | M2 | 7 | 3 | 1 | 3 | @fig:matrices-endgame-kpk-m2 |
| `endgame_krk_m3` | M3 | 7 | 3 | 1 | 3 | @fig:matrices-endgame-krk-m3 |
| `endgame_kqk_m4` | M4 | 7 | 3 | 1 | 3 | @fig:matrices-endgame-kqk-m4 |
| `full_board_m5` | M5+M6 | 22 | 18 | 0 | 4 | @fig:matrices-full-board-m5-part1, @fig:matrices-full-board-m5-part2 |
| `eval_uncertainty_m7` | M7 | 7 | 7 | 0 | 0 | @fig:matrices-eval-uncertainty-m7 |
| `hierarchical_m8` | M8 | 14 | 14 | 0 | 0 | @fig:matrices-hierarchical-m8 |
| `kriegspiel_krk_m9` | M9 | 14 | 14 | 0 | 0 | @fig:matrices-kriegspiel-krk-m9-part1, @fig:matrices-kriegspiel-krk-m9-part2, @fig:matrices-kriegspiel-krk-m9-part3 |
| `perception_m10` | M10 | 22 | 18 | 0 | 4 | @fig:matrices-perception-m10-part1, @fig:matrices-perception-m10-part2 |
| `multiagent_m11` | M11 | 22 | 18 | 0 | 4 | @fig:matrices-multiagent-m11-part1, @fig:matrices-multiagent-m11-part2 |
| `learning_m12` | M12 | 7 | 5 | 0 | 2 | @fig:matrices-learning-m12 |
| `strategic_regime` | strategic_exemplar | 5 | 5 | 0 | 0 | @fig:matrices-strategic-regime |

: Declared tensors of each packaged document and how the heatmap supplement
shows them (138 drawn in all): in full, by slice or at a stated
position, summarised from a tablebase sidecar, or listed because the document
declares them without inline values. {#tbl:supp-matrices}

![Hexapawn exact active inference agent (black) (`hexapawn_m0_black`; family M0, tier T-A): every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `A_m0` (a), `A_m1` (b), `C_m0` (c), `D_f0` (d), `B_f0` (e–h, by slice), `E` (i), `C_m1` (j). Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_hexapawn_m0_black.png){#fig:matrices-hexapawn-m0-black}

![Hexapawn exact active inference agent (white) (`hexapawn_m0_white`; family M0, tier T-A): every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `A_m0` (a), `A_m1` (b), `C_m0` (c), `D_f0` (d), `B_f0` (e–h, by slice), `E` (i), `C_m1` (j). Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_hexapawn_m0_white.png){#fig:matrices-hexapawn-m0-white}

![Gardner 5x5 minichess active inference agent (`minichess_gardner_m1`; family M1, tier T-C): every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `A_sq` (a), `A_m25` (b), `A_m26` (c), `C_m28` (d), `A_m28` (e), `B_f27` (f), `B_f28` (g), `D_f27` (h), `W_opp` (i), `C_m29` (j), `eval_bins` (k), `beta_opp` (l), `W_eval` (m). Scalars printed in the box: `k_eval`, `draw_band`, `gamma`. Declared without inline values and listed, not drawn: `A_m27`, `A_m29`, `B_board`, `E`. Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_minichess_gardner_m1.png){#fig:matrices-minichess-gardner-m1}

![KPvK exact endgame active inference agent (`endgame_kpk_m2`; family M2, tier T-B+T-C): every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `B_f0` (a–d, summarised from the tablebase sidecar), `C_m1` (e), `E` (f). Scalars printed in the box: `gamma`. Declared without inline values and listed, not drawn: `A_m0`, `A_m1`, `D_f0`. Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_endgame_kpk_m2.png){#fig:matrices-endgame-kpk-m2}

![KRvK exact endgame active inference agent (`endgame_krk_m3`; family M3, tier T-B+T-C): every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `B_f0` (a, b, d, summarised from the tablebase sidecar), `C_m1` (c), `E` (e). Scalars printed in the box: `gamma`. Declared without inline values and listed, not drawn: `A_m0`, `A_m1`, `D_f0`. Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_endgame_krk_m3.png){#fig:matrices-endgame-krk-m3}

![KQvK exact endgame active inference agent (`endgame_kqk_m4`; family M4, tier T-B+T-C): every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `B_f0` (a, b, d, summarised from the tablebase sidecar), `C_m1` (c), `E` (e). Scalars printed in the box: `gamma`. Declared without inline values and listed, not drawn: `A_m0`, `A_m1`, `D_f0`. Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_endgame_kqk_m4.png){#fig:matrices-endgame-kqk-m4}

![Full-board chess active inference agent with opponent-type inference (`full_board_m5`; family M5+M6, tier T-C), part 1 of 2: every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `A_sq` (a), `A_m64` (b), `A_m65` (c), `A_m66` (d), `A_m67` (e), `A_m69` (f), `D_f68` (g). Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_full_board_m5_part1.png){#fig:matrices-full-board-m5-part1}

![Full-board chess active inference agent with opponent-type inference (`full_board_m5`; family M5+M6, tier T-C), part 2 of 2: every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `B_f68` (h), `B_f69` (i), `W_opp` (j), `C_m70` (k), `C_m69` (l), `beta_opp` (m), `eval_bins` (n), `W_eval` (o). Scalars printed in the box: `k_eval`, `draw_band`, `gamma`. Declared without inline values and listed, not drawn: `A_m68`, `A_m70`, `B_board`, `E`. Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_full_board_m5_part2.png){#fig:matrices-full-board-m5-part2}

![Chess metareasoning: when to search deeper (evaluation uncertainty) (`eval_uncertainty_m7`; family M7, tier T-A): every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `A_m0` (a), `A_m1` (b), `B_f0` (c–d, by slice), `C_m2` (e), `C_m3` (f), `D_f0` (g), `gap_thresholds` (h). Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_eval_uncertainty_m7.png){#fig:matrices-eval-uncertainty-m7}

![Hierarchical chess model: strategic plans over the full-board planner (`hierarchical_m8`; family M8, tier T-A): every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `A_m0` (a), `A_m1` (b), `A_m2` (c), `D_f0` (d), `B_f0` (e–h, by slice), `C_m0` (i), `B_f1` (j–m, by slice), `D_f1` (n), `W_plan` (o), `C_m1` (p), `C_m2` (q), `E` (r). Scalars printed in the box: `plan_commitment`, `gamma_plan`. Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_hierarchical_m8.png){#fig:matrices-hierarchical-m8}

![Blind KRK Kriegspiel agent with an exact belief over the hidden king (`kriegspiel_krk_m9`; family M9, tier T-C), part 1 of 3: every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `A_m2` (a), `A_m3` (b), `A_m4` (c, at position Kb8 Rg1), `B_f0` (d, at position Kb8 Rg1). Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_kriegspiel_krk_m9_part1.png){#fig:matrices-kriegspiel-krk-m9-part1}

![Blind KRK Kriegspiel agent with an exact belief over the hidden king (`kriegspiel_krk_m9`; family M9, tier T-C), part 2 of 3: every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `B_white` (e–f, at position Kb8 Rg1), `A_m0` (g–k, at position Kb8 Rg1). Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_kriegspiel_krk_m9_part2.png){#fig:matrices-kriegspiel-krk-m9-part2}

![Blind KRK Kriegspiel agent with an exact belief over the hidden king (`kriegspiel_krk_m9`; family M9, tier T-C), part 3 of 3: every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `C_m0` (l), `A_m1` (m, at position Kb8 Rg1), `C_m1` (n), `A_m5` (o, at position Kb8 Rg1), `D_f0` (p, at position Kb8 Rg1), `C_m4` (q), `C_m5` (r). Scalars printed in the box: `p_capture`. Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_kriegspiel_krk_m9_part3.png){#fig:matrices-kriegspiel-krk-m9-part3}

![Perceptual full-board chess agent with noisy square observations (`perception_m10`; family M10, tier T-C), part 1 of 2: every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `A_sq` (a), `A_m64` (b), `A_m65` (c), `A_m66` (d), `A_m67` (e). Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_perception_m10_part1.png){#fig:matrices-perception-m10-part1}

![Perceptual full-board chess agent with noisy square observations (`perception_m10`; family M10, tier T-C), part 2 of 2: every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `A_m69` (f), `B_f68` (g), `B_f69` (h), `C_m69` (i), `W_opp` (j), `D_f68` (k), `beta_opp` (l), `W_eval` (m), `C_m70` (n), `eval_bins` (o). Scalars printed in the box: `k_eval`, `draw_band`, `gamma`. Declared without inline values and listed, not drawn: `A_m68`, `A_m70`, `B_board`, `E`. Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_perception_m10_part2.png){#fig:matrices-perception-m10-part2}

![Full-board chess agent with a theory-of-mind opponent type (depth 1) (`multiagent_m11`; family M11, tier T-C), part 1 of 2: every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `A_sq` (a), `A_m64` (b), `A_m65` (c), `A_m66` (d), `A_m67` (e), `A_m69` (f). Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_multiagent_m11_part1.png){#fig:matrices-multiagent-m11-part1}

![Full-board chess agent with a theory-of-mind opponent type (depth 1) (`multiagent_m11`; family M11, tier T-C), part 2 of 2: every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `B_f68` (g), `B_f69` (h), `W_opp` (i), `C_m69` (j), `D_f68` (k), `beta_opp` (l), `W_eval` (m), `C_m70` (n), `eval_bins` (o). Scalars printed in the box: `k_eval`, `draw_band`, `gamma`. Declared without inline values and listed, not drawn: `A_m68`, `A_m70`, `B_board`, `E`. Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_multiagent_m11_part2.png){#fig:matrices-multiagent-m11-part2}

![Learning opponent precisions and opening habits from games (`learning_m12`; family M12, tier T-A): every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `W_opp` (a), `D_f0` (b), `beta_prior` (c), `beta_bounds` (d). Scalars printed in the box: `e_alpha`. Declared without inline values and listed, not drawn: `A_m0`, `E`. Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_learning_m12.png){#fig:matrices-learning-m12}

![Chess Strategic Regime POMDP (`strategic_regime`; family strategic_exemplar, tier T-A): every declared tensor, one heatmap panel per tensor or slice, titled with its GNN name and declared shape. Panels: `A` (a), `B` (b–d, by slice), `C` (e), `D` (f), `E` (g). Probabilities share one sequential scale fixed at zero to one; preferences and weights use a diverging scale centred at zero. Every value is read from the parsed document or its digest-pinned sidecar: these are declared parameters, not fitted estimates.](../figures/matrices_strategic_regime.png){#fig:matrices-strategic-regime}

```{=latex}
\clearpage
```



---



# Supplement S4: Formal decision models and experimental estimands {#sec:supp-formalism}

## Rule state and opponent policy {#sec:supp-formalism-state}

Let $x$ contain the piece placement, mover, castling rights, en passant
state, draw clock, and sufficient repetition history for the declared
rules. Including the draw and repetition state makes legality and
termination depend on $x$ and the move. Write $\mathcal A(x)$ for its
legal moves and $F(x,u)$ for the state after move $u$. Under a fixed
stationary opponent policy $L_k$, a decision epoch of the agent has the
conditional transition kernel

$$
P_k(y\mid x,u)
= \sum_{r\in\mathcal A(x')} L_k(r\mid x')\,
  \mathbf 1\{y=F(x',r)\}, \qquad x'=F(x,u).
$$ {#eq:policy-kernel}

If the agent move ends the game, its transition goes directly to an absorbing
outcome. Reply moves that end the game also enter the corresponding absorbing
outcome. Ordinary chess specifies the move tree and its terminal outcomes.
The opponent's choice rule supplies the probabilities in this single-agent
reduction [@shapley1953stochastic; @kaelbling1998pomdp]. An unknown
stationary $K$ makes $(x,q)$ the state for planning, with the conditional
update in @eq:type-update. An opponent whose behaviour also depends on
time, an internal state, or earlier moves outside $x$ can violate this
model.

## Leaf costs and beam recursion {#sec:supp-formalism-recursion}

Let $e(z)$ be the agent-side feature evaluation at a leaf $z$, with
logistic slope $k_e$ and draw band $b_e$. The heuristic forecast has
$p_W=\ell(k_e[e(z)-b_e])$, $p_L=\ell(k_e[-e(z)-b_e])$, and
$p_D=\max(0,1-p_W-p_L)$, where $\ell(t)=(1+\exp(-t))^{-1}$.
A detected terminal position has a point-mass outcome. Write $L(z)$
for the forecast-weighted cost under the outcome preferences plus the
interpolated evaluation cost. In the declared full-board setting, the
scores used for the three search cases are

$$
\begin{aligned}
G_h(x,u,q) &= L(x') && \text{if }x'\text{ is terminal or }h=1,\\
G_2(x,u,q) &= \sum_{r} m_q(r\mid x')L(F(x',r))-\omega I_q
   && \text{if }x'\text{ is nonterminal},\\
G_h(x,u,q) &= \sum_{r\in\mathcal B_r}\widetilde m_q(r\mid x')
      V_{h-2}(F(x',r),q'_r)-\omega I_q
   && \text{if }x'\text{ is nonterminal and }h>2.
\end{aligned}
$$ {#eq:beam-recursion}

Here $\mathcal B_r$ retains the highest-probability replies and
$\widetilde m_q$ divides their probabilities by their sum. At a subsequent
agent node, $V_h$ is $L$ for a detected terminal outcome and otherwise the
softmax-weighted mean of $G_h$ over its own-move beam. The belief argument
$q'_r$ is the Bayes update under reply $r$, or the incoming belief in the
fixed-belief ablation. The information term always uses the full legal reply
distribution in @eq:type-information. The cheapest reply-leaf terminal check can
miss stalemate. These details separate exact sums for the declared
likelihood from bounded search over the game tree.

## Observation entropy and preference cost {#sec:supp-formalism-observation}

For a single modality with predictive joint $Q(s,o)=Q(s)P(o\mid s)$ and
preference distribution $P_C(o)$, the sum of risk and ambiguity is

$$
D_{\mathrm{KL}}\!\left(Q(O)\Vert P_C(O)\right)+H_Q(O\mid S)
=\mathbb E_Q[-\log P_C(O)]-I_Q(S;O).
$$ {#eq:modal-risk-identity}

This follows by expanding the KL into expected negative log preference
minus $H_Q(O)$. Reporting $H_Q(O)$ alone measures marginal predictive
uncertainty. In the implemented full-board diagnostics, the outcome
entropy uses the win/draw/loss forecast and the ambiguity uses the
square-channel likelihood. Kriegspiel supplies a contrasting case in which
the referee is deterministic conditional on the square and attempted move,
so its observation entropy given the square is zero. Then the reply entropy
equals its information about the hidden square.

## Estimands for game scores and model contrasts {#sec:supp-formalism-contrasts}

For the ratings, $R_i-R_j$ determines the fitted expected *score* of
player $i$ against $j$, where a draw contributes half a point. The
estimate is conditional on the opponent pool and paired opening schedule.
E16 contrasts compare two settings at a fixed horizon and then subtract
that rating contrast between horizons (@sec:interactions). For the
simultaneous analysis the two subtractions are carried through each aligned
rating bootstrap draw. Let $\widehat d_j$ be the recorded contrast,
$d_j^{(b)}$ its value in draw $b$, and $s_j$ the draw standard
deviation. The family-wise diagnostic uses the empirical upper quantile of
$\max_j |d_j^{(b)}-\widehat d_j|/s_j$ and applies the same multiplier
to the standard deviation of every contrast. This is a descriptive,
exploratory check on the ten archived contrasts. Its scope is the recorded
schedule and its bootstrap, and it supplies no pre-specified equivalence
margin.

E17 instead compares matched games. At a fixed shrinkage level, an analysis
unit holds the true opponent type, opening, colour, and seed fixed. The
archived Brier and log-loss contrasts subtract the baseline forecast score
from the strongest-weight forecast score at the same reply checkpoint.
The comparison at the checkpoint carries forward the last forecast in
earlier-finishing games. The change in predictive score and the change in
chess score answer different questions, even when computed on the same
matched units.



---



# References

::: {#refs}
:::

```{=html}
</div>
```
