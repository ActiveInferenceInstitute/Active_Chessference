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
experiment, the agent queried the deep search on {{E4_QUERY_RATE}}% of
positions. Its choice agreed with the deep choice on {{E4_EFE_AGREE}}% of
positions, against {{E4_SHALLOW_AGREE}}% for always-shallow, at
{{E4_EFE_SECONDS}} s per move against {{E4_DEEP_SECONDS}} s for always-deep
(@fig:metareasoning). The rule is myopic: it weighs one deeper search, not a
sequence of them, and the likelihoods that drive it come from one recorded
calibration run. Policies that plan over several computations
[@hay2012selecting] were not tested.

![Selective look-ahead (M7, E4). Panel (a) gives the share of tested positions where each policy agrees with the configured reference search. Panel (b) gives mean wall time in seconds per move on the recorded machine. The query rule compares expected correctness cost and information against the additional computation cost. Agreement measures reproduction of this reference's choice.](../../output/figures/e04_metareasoning.png){#fig:metareasoning}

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
level-1 horizon each played {{E7_GAMES}} games against each baseline. Both won
{{E7_FLAT_TAC_WINS}} and {{E7_HIER_TAC_WINS}} of them against the typed
tactician and {{E7_FLAT_GREEDY_WINS}} and {{E7_HIER_GREEDY_WINS}} against the
greedy material player, at {{E7_FLAT_SECONDS}} and {{E7_HIER_SECONDS}} s per
move. Over {{E7_UPDATES}} level-3 updates the plan was attack in
{{E7_ATTACK}}% and convert in {{E7_CONVERT}}%, with {{E7_SWITCHES}}
switches. The trace of the first game shows the plan following the situation
(@fig:plan-trace). The belief favours attack from the first update
({{E7_TRACE_START}}) and sharpens to {{E7_TRACE_PEAK}} through the opening,
even after the agent goes ahead in material. At ply {{E7_TRACE_FLIP_PLY}}, with
the game in the middlegame and the agent still ahead, it moves to convert
({{E7_TRACE_CONVERT}}). The level-3 model therefore acts and costs almost
nothing, but these opponents are too weak for it to change a result; the
experiment is a working test of the hierarchy, not evidence that it helps.

![The level-3 plan belief of the hierarchical agent (M8) at each plan update of its first game in E7, stacked over the four declared plans. Attack dominates through the opening; once the observed phase reaches the middlegame with the agent ahead in material, the belief moves to convert. One game, against a weak opponent: an illustration of the mechanism, not a measure of its value.](../../output/figures/e07_plan_trace.png){#fig:plan-trace}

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
{{E11_MIRROR_MASS}} on mirror and {{E11_TACTICIAN_MASS}} on the tactician. Because the mirror scores replies with the same
features as the tactician, the two types are hard to tell apart, and the
experiment reports that ambiguity rather than hiding it.

## How the epistemic weight affects probing moves (E6) {#epistemic-weight-ablation-e6}

Declaring `parameter_information_gain: excluded` removes the opponent-type
information gain from $G$ while still reporting it. Across the probing
experiment's {{E6_DECISIONS}} decisions, the epistemic term changed the chosen
move in {{E6_CHANGED}}% of them, at a mean pragmatic cost of {{E6_COST}} nats.
The type-entropy drop per opponent move was {{E6_DROP_WITH}} nats with the term
and {{E6_DROP_WITHOUT}} without it, and the median number of opponent moves
needed to identify each type was the same in both conditions
(@fig:probing). Within the
preference scale of @sec:fullboard-objective, probing is rare and cheap: the
term acts as a tie-breaker among nearly equal moves. Against these synthetic
opponents, whose moves are informative whatever the agent plays, it buys
little extra identification speed. Whether probing pays off against
opponents whose types are harder to distinguish is tested next
(@sec:probing-distinguishability).

![Probing (E6): the full-board agent with the opponent-type information gain in $G$ (dark red) and with it excluded (dark grey). (a) Mean drop in the entropy of the type posterior per opponent move, in nats; (b) the median number of opponent moves before the posterior's mode is the true type, against each synthetic type. Synthetic opponents only; the effect of probing against harder-to-distinguish types is not measured.](../../output/figures/e06_probing.png){#fig:probing}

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
{{E17_PROTOCOL_REFERENCE_POSITIONS_VALUE}}
fixed positions, the mean Jensen–Shannon divergence between the typed reply
distributions falls from {{E17_DIST_S0_JS_TYPED}} nats at the declared types to
{{E17_DIST_S0_5_JS_TYPED}}, {{E17_DIST_S0_8_JS_TYPED}} and
{{E17_DIST_S0_95_JS_TYPED}} at $s$ = {{E17_DIST_S0_5_S}}, {{E17_DIST_S0_8_S}}
and {{E17_DIST_S0_95_S}}. This pairwise divergence summarizes how separated
the likelihoods are. The agent's information gain at a decision is instead
the generalized Jensen–Shannon divergence of the likelihoods weighted by
its current posterior (@eq:type-information; [@lin1991divergence]). On the fixed
positions, the information one reply carries under an equal prior over
the three typed hypotheses falls from {{E17_DIST_S0_INFO_TYPED}} to
{{E17_DIST_S0_95_INFO_TYPED}} nats (@fig:probing-distinguishability).
Identical type-conditioned reply distributions would give zero information
about which of those types replied. The independent uniform hypothesis can
remain distinguishable from that group. The declared horizon-two agent, with
epistemic weight $\omega$ of 0, 1, 4 or 16, played
{{E17_PROTOCOL_GAMES_VALUE}} games against the three typed opponents,
{{E17_PROTOCOL_GAMES_PER_CELL_VALUE}} for each combination of $s$ and
$\omega$. A matched unit holds shrinkage, true type, opening, colour, and seed
fixed across weights, with $\omega=0$ as the reference. The historical
bootstrap resamples complete units within each shrinkage and true-type
stratum and applies the same draw to every weight. This keeps the common
opening, side, and sampled opponent variation in the comparison.

Against the declared types, probing helps. With $\omega$ = 16 the true
type's posterior after ten opponent moves is {{E17_CELL_S0_W16_POST10}}
against {{E17_CELL_S0_W0_POST10}} without the term, a benefit of
{{E17_BENEFIT_POSTERIOR_10_S0_W16_VALUE}}
[{{E17_BENEFIT_POSTERIOR_10_S0_W16_LOW}},
{{E17_BENEFIT_POSTERIOR_10_S0_W16_HIGH}}]. The move at which the type is
stably identified comes {{E17_BENEFIT_IDENTIFICATION_S0_W16_VALUE}} opponent
moves sooner, an interval of [{{E17_BENEFIT_IDENTIFICATION_S0_W16_LOW}},
{{E17_BENEFIT_IDENTIFICATION_S0_W16_HIGH}}] that includes zero, consistent
with the limited identification result in E6. The experiments use different
identification summaries. E17's stable identification is the first reply from
which the modal type stays correct through the observation window. The
measure carries the last belief after an early finish and records a value
one beyond the window when the type is still unidentified. As the types
converge, the posterior after ten moves without the term falls to
{{E17_CELL_S0_5_W0_POST10}}, {{E17_CELL_S0_8_W0_POST10}} and
{{E17_CELL_S0_95_W0_POST10}}, the last barely above the third that is chance
among the typed hypotheses. The slope of the $\omega$ = 16 posterior benefit
against $s$ is
{{E17_TREND_POSTERIOR_10_W16_SLOPE}} [{{E17_TREND_POSTERIOR_10_W16_LOW}},
{{E17_TREND_POSTERIOR_10_W16_HIGH}}] per unit of shrinkage. The fitted trend
declines over the sampled grid, despite nonmonotone cell estimates. At
$s$ = {{E17_DIST_S0_95_S}}, the $\omega$ = 4 posterior
benefit is {{E17_BENEFIT_POSTERIOR_10_S0_95_W4_VALUE}}
[{{E17_BENEFIT_POSTERIOR_10_S0_95_W4_LOW}},
{{E17_BENEFIT_POSTERIOR_10_S0_95_W4_HIGH}}]. This small gain is exploratory
because the intervals are unadjusted across weight-by-shrinkage contrasts.

The agent does not stop probing; what it can buy shrinks
(@fig:probing-cost). At $\omega$ = 16 it changes
{{E17_CELL_S0_W16_CHANGED}}%, {{E17_CELL_S0_5_W16_CHANGED}}%,
{{E17_CELL_S0_8_W16_CHANGED}}% and {{E17_CELL_S0_95_W16_CHANGED}}% of its
decisions across the four values of $s$. The expected information bought per
decision falls from {{E17_CELL_S0_W16_INFO}} to {{E17_CELL_S0_95_W16_INFO}}
nats, while the expected cost paid falls only from {{E17_CELL_S0_W16_COST}}
to {{E17_CELL_S0_95_W16_COST}} nats. When the likelihoods agree on a reply
distribution, the posterior on those hypotheses stays proportional to its
prior. Near agreement, the extent of separation depends on the reply
likelihoods and the current type belief at that position. The best
move's advantage over the average grows from {{E17_DIST_S0_REL_HEADROOM}} to
{{E17_DIST_S0_95_REL_HEADROOM}} times as the types converge, but the absolute
information on offer falls on the reference positions. Lindley's expected
information quantifies the opportunity to learn [@lindley1956measure].
Its value for play also depends on whether using that information changes
a consequential future choice.

Every score contrast interval includes zero. The agent scored a win in
{{ARCH_E17_WINS}} of {{ARCH_E17_TOTAL}} games. The material rule adjudicated
{{E17_ADJUDICATED_GAMES}} games at the move cap. Across
{{E17_TRANSLATION_PAIRS}} paired games $\omega$ = 16 changed the
identification move in {{E17_ID_DIFFERS}}% of pairs but the score in only
{{E17_SCORE_DIFFERS}}%. In at least one comparison the changed play took
longer to finish: at the
declared weight against the declared types, the plies saved are
{{E17_BENEFIT_PLIES_SAVED_S0_W1_VALUE}}
[{{E17_BENEFIT_PLIES_SAVED_S0_W1_LOW}}, {{E17_BENEFIT_PLIES_SAVED_S0_W1_HIGH}}],
a delay rather than a saving. The declared weight also changes
{{E17_CELL_S0_W1_CHANGED}}% of decisions here, against E6's
{{E6_CHANGED}}%. The timing of the changed choices is consistent with
the different game lengths contributing. {{E17_CELL_S0_W1_CHANGED_LATE}}%
of the changes fall beyond the {{E6_PLIES}} plies that E6's games lasted, at
a median ply of {{E17_CELL_S0_W1_CHANGED_MEDIAN_PLY}}, where the term breaks
near-ties in won endings. The opponents are synthetic and weak, the agent
plans two plies, and the precision axis (types blurring into noise rather
than into each other) was not run. A test where identification decides the
result needs stronger opponents, or a game in which private information
conceals the type for longer, such as poker [@southey2005bayes] or
Kriegspiel (@sec:hidden).

![Probing as synthetic opponent types converge (E17). Panel (a) shows mean pairwise Jensen–Shannon divergence, information under an equal prior over typed opponents, and probing headroom on fixed reference positions, in nats per reply on a log scale. Shrinkage ticks in panels (a), (c), and (d) are spaced by $-\log_{10}(1-s)$. Panel (b) shows the mean posterior of the true type by observed replies, with 95% bands for the reference and strongest weight. Panel (c) shows the change at ten replies relative to the reference. Panel (d) gives the change in game points. Each contrast uses matched opening, colour, true type, and seed within shrinkage. Intervals are unadjusted 95% bootstrap intervals. The highest-shrinkage posterior gain at the middle weight is exploratory, and all score intervals include zero.](../../output/figures/probing_distinguishability.png){#fig:probing-distinguishability}

![What probing costs (E17), against the shrinkage $s$ with ticks spaced by $-\log_{10}(1-s)$. Panel (a) shows the share of decisions on which each epistemic weight chose differently from $\omega$ = 0 on the same evaluations. Panels (b) and (c) show the expected cost paid (dark grey) and the expected information about the type bought (dark red), in nats per decision, with 95% bootstrap intervals. Synthetic opponents under a matched model.](../../output/figures/probing_cost.png){#fig:probing-cost}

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
| {{E17_DIST_S0_S}} | {{ARCH_E17_S_0_0_BRIER}} | {{ARCH_E17_S_0_0_LOG}} | {{ARCH_E17_S_0_0_SCORE}} | {{ARCH_E17_S_0_0_REACH_REF}} / {{ARCH_E17_S_0_0_REACH_WEIGHT}} |
| {{E17_DIST_S0_5_S}} | {{ARCH_E17_S_0_5_BRIER}} | {{ARCH_E17_S_0_5_LOG}} | {{ARCH_E17_S_0_5_SCORE}} | {{ARCH_E17_S_0_5_REACH_REF}} / {{ARCH_E17_S_0_5_REACH_WEIGHT}} |
| {{E17_DIST_S0_8_S}} | {{ARCH_E17_S_0_8_BRIER}} | {{ARCH_E17_S_0_8_LOG}} | {{ARCH_E17_S_0_8_SCORE}} | {{ARCH_E17_S_0_8_REACH_REF}} / {{ARCH_E17_S_0_8_REACH_WEIGHT}} |
| {{E17_DIST_S0_95_S}} | {{ARCH_E17_S_0_95_BRIER}} | {{ARCH_E17_S_0_95_LOG}} | {{ARCH_E17_S_0_95_SCORE}} | {{ARCH_E17_S_0_95_REACH_REF}} / {{ARCH_E17_S_0_95_REACH_WEIGHT}} |

: Differences within {{ARCH_E17_S_0_0_PAIRS}} complete matched game pairs per shrinkage. An earlier finish carries forward its last forecast. The reach counts show how often that convention was needed in each condition. {#tbl:probing-archived-scores}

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

![Archived paired forecast and score differences (E17). The strongest weight is compared with the reference over {{ARCH_E17_S_0_0_PAIRS}} complete pairs per shrinkage. Shrinkage ticks are spaced by $-\log_{10}(1-s)$. Panels (a) and (b) plot the mean multiclass Brier and log-loss differences at reply ten, with lower values favouring the strongest weight. Panel (c) shows the paired game-score contrast in points. Panel (d) counts games reaching the checkpoint in each condition. Earlier finishes retain their last forecast. All displayed score differences are exploratory point estimates.](../../output/figures/probing_archived_scores.png){#fig:probing-archived-scores}
