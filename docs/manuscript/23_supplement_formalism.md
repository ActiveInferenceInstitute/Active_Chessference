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
