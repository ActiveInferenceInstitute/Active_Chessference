# Opponent inference and selective search on the full board {#sec:fullboard}

## Opponent types and the reply likelihood {#sec:fullboard-types}

The full-board model (families M5 and M6) observes the board and makes
uncertainty about its opponent explicit. Its eventual outcome forecast reflects
the limits of search and evaluation. Hidden factor `s_f68` is the opponent's type, one of
{{FB_TYPES}} hypotheses: a uniform random mover, a materialist, a positional
player and a tactician. A type is a precision $\beta_k$ (zero for the uniform
type, {{FB_BETA_TYPED}} for the others) and a weight vector $W_k$ over
{{FB_FEATURES}} deterministic, colour-antisymmetric features: material,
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
{{FB_K_EVAL}} per pawn and a draw band of {{FB_DRAW_BAND}} pawns. It is a
heuristic forecast at a nonterminal leaf. Terminal checks use the rules
and game history to assign a point-mass outcome. The cheaper check at
reply leaves can miss stalemate, as discussed in @sec:disc-limitations.
A second preference modality, `o_m70`,
is a readout of $e$ in {{FB_EVAL_BINS}} bins spanning
$\pm${{FB_EVAL_MAX}} pawns, with a linear log preference of slope
{{FB_LAMBDA_EVAL}} per pawn. This is the layered preference of the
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
For horizons beyond {{FB_HORIZON}} plies, the expected continuation supplies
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
{{FB_GAMMA}}. It selects the lowest-$G$ move, breaking ties in sorted UCI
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
$\sigma(-2, 0, 2)$, which places {{A1_P_DRAW_C2}} of its mass on a draw, a
certain win has KL risk {{A1_KL_CERTAIN_C2}} nats and a {{A1_LIKELY_WIN}}% win only
{{A1_KL_LIKELY_C2}} nats. An agent with these preferences declined a
mate in one (it played {{A1_KL2_MATE}} instead of Ra8#) and left a hanging
queen ({{A1_KL2_QUEEN}} instead of Bxg5), because the information gain
about the opponent outweighed the queen. Sharper preferences, with log
preferences of {{FB_C_LOSS}}, 0 and {{FB_C_WIN}} nats for loss, draw and win,
solve both positions.

**KL risk saturates near certainty.** Even with sharp preferences, once
$p(\text{win})$ approaches one the KL risk of different moves differs only in
the shape of vanishing loss and draw tails and is not monotone in
$p(\text{win})$. From K+Q+R against a lone king, with a random opponent, the
KL-risk agent mated in {{A1_KL8_MATES}} of {{A1_GAMES}} games and took
{{A1_KL8_PLIES}} plies on average. Expected cost, which is linear in the
outcome probabilities, mated in {{A1_COST8_MATES}} of {{A1_GAMES}}
({{A1_COST8_PLIES}} plies). The declared model, which adds the evaluation
readout, mated in {{A1_DECLARED_MATES}} of {{A1_GAMES}}
({{A1_DECLARED_PLIES}} plies).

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
the two types differ only when material is at stake. Over {{E5_GAMES}} games
per type (E5), the posterior mode was correct for the uniform type in
{{E5_UNIFORM_CORRECT}}, the materialist in {{E5_MAT_CORRECT}}, the positional
player in {{E5_POS_CORRECT}} and the tactician in {{E5_TAC_CORRECT}}. Against
the baselines the agent won {{B_RANDOM_WINS}} of {{B_GAMES}} games against a
random mover and {{B_GREEDY_WINS}} of {{B_GAMES}} against the greedy material
player, with {{B_ILLEGAL}} illegal moves in {{B_PLIES}} re-checked plies.
These opponents are synthetic and the counts are not ratings; ratings are in
@sec:ratings.

![Why the agent chose its move, in three positions: the expected free energy of the eight lowest-G candidates, as differences from the chosen move (bright red label). Dark grey bars are differences in expected cost, dark red bars the negated difference in information gain about the opponent's type, and the black tick the total difference in G. Pragmatic cost decides all three positions; the epistemic term is visible but small, and largest in the queen-en-prise position.](../../output/figures/efe_decomposition.png){#fig:decomposition}

![The opponent-type posterior after each observed opponent move, in one seeded game against each synthetic type (panel titles), updated by Bayes' rule with the reply likelihood of @eq:reply. The true type's line is drawn thicker and the dotted line marks the uniform prior. The uniform, positional and tactical types are identified within a few moves; the materialist game ends in mate before that type separates from the positional one, because the two differ only when material is at stake.](../../output/figures/opponent_posteriors.png){#fig:posteriors}
