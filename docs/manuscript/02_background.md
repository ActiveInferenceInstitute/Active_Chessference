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
