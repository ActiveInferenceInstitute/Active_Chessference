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
{{E14_GAMES}} new games over {{E14_PAIRINGS}} pairings, and every rating
was refitted on the {{E14_JOINT_GAMES}} games of E12 and E14 together, so all
points share one scale. The joint fit moves E12's ratings slightly: horizon two
rates {{E14_GNN_H2_ELO}} here and {{E12_GNN_H2_ELO}} in E12 alone.

| Horizon | Beams | Elo | 95% interval | Positions per move |
|--------:|------:|----:|-------------:|-------------------:|
| {{E14_CELL_GNN_H3_B1_HORIZON}} | {{E14_CELL_GNN_H3_B1_BEAM}} | {{E14_CELL_GNN_H3_B1_ELO}} | {{E14_CELL_GNN_H3_B1_LOW}}–{{E14_CELL_GNN_H3_B1_HIGH}} | {{E14_CELL_GNN_H3_B1_EVALS}} |
| {{E14_CELL_GNN_H3_B2_HORIZON}} | {{E14_CELL_GNN_H3_B2_BEAM}} | {{E14_CELL_GNN_H3_B2_ELO}} | {{E14_CELL_GNN_H3_B2_LOW}}–{{E14_CELL_GNN_H3_B2_HIGH}} | {{E14_CELL_GNN_H3_B2_EVALS}} |
| {{E14_CELL_GNN_H3_HORIZON}} | {{E14_CELL_GNN_H3_BEAM}} | {{E14_CELL_GNN_H3_ELO}} | {{E14_CELL_GNN_H3_LOW}}–{{E14_CELL_GNN_H3_HIGH}} | {{E14_CELL_GNN_H3_EVALS}} |
| {{E14_CELL_GNN_H3_B8_HORIZON}} | {{E14_CELL_GNN_H3_B8_BEAM}} | {{E14_CELL_GNN_H3_B8_ELO}} | {{E14_CELL_GNN_H3_B8_LOW}}–{{E14_CELL_GNN_H3_B8_HIGH}} | {{E14_CELL_GNN_H3_B8_EVALS}} |
| {{E14_CELL_GNN_H4_B1_HORIZON}} | {{E14_CELL_GNN_H4_B1_BEAM}} | {{E14_CELL_GNN_H4_B1_ELO}} | {{E14_CELL_GNN_H4_B1_LOW}}–{{E14_CELL_GNN_H4_B1_HIGH}} | {{E14_CELL_GNN_H4_B1_EVALS}} |
| {{E14_CELL_GNN_H4_HORIZON}} | {{E14_CELL_GNN_H4_BEAM}} | {{E14_CELL_GNN_H4_ELO}} | {{E14_CELL_GNN_H4_LOW}}–{{E14_CELL_GNN_H4_HIGH}} | {{E14_CELL_GNN_H4_EVALS}} |
| {{E14_CELL_GNN_H4_B4_HORIZON}} | {{E14_CELL_GNN_H4_B4_BEAM}} | {{E14_CELL_GNN_H4_B4_ELO}} | {{E14_CELL_GNN_H4_B4_LOW}}–{{E14_CELL_GNN_H4_B4_HIGH}} | {{E14_CELL_GNN_H4_B4_EVALS}} |

: Internal Elo of every horizon-and-beam cell (agent and reply beams equal),
refitted jointly with E12, and the positions each evaluates per move. {#tbl:grid}

In the joint fit the depth sweep confirms diminishing returns. The second ply
gains {{E14_STEP_DEPTH_GNN_H2_GAIN}} Elo [{{E14_STEP_DEPTH_GNN_H2_LOW}},
{{E14_STEP_DEPTH_GNN_H2_HIGH}}], {{E14_STEP_DEPTH_GNN_H2_PER_DOUBLING}} per
doubling of positions evaluated, and the third {{E14_STEP_DEPTH_GNN_H3_GAIN}}
[{{E14_STEP_DEPTH_GNN_H3_LOW}}, {{E14_STEP_DEPTH_GNN_H3_HIGH}}],
{{E14_STEP_DEPTH_GNN_H3_PER_DOUBLING}} per doubling. The fourth gains nothing measurable at any width (@tbl:grid;
@fig:grid-contrasts). At equal beams, one more ply
changes the rating by {{E14_DEPTH_GNN_H4_B1_GAIN}}
[{{E14_DEPTH_GNN_H4_B1_LOW}}, {{E14_DEPTH_GNN_H4_B1_HIGH}}] with single
beams, {{E14_DEPTH_GNN_H4_GAIN}} [{{E14_DEPTH_GNN_H4_LOW}},
{{E14_DEPTH_GNN_H4_HIGH}}] with beams of two, and
{{E14_DEPTH_GNN_H4_B4_GAIN}} [{{E14_DEPTH_GNN_H4_B4_LOW}},
{{E14_DEPTH_GNN_H4_B4_HIGH}}] with beams of four, at
{{E14_DEPTH_GNN_H4_B4_COST}} times the cost.

Width is not monotone. At horizon three, doubling single beams gains
{{E14_WIDTH_GNN_H3_B2_GAIN}} [{{E14_WIDTH_GNN_H3_B2_LOW}},
{{E14_WIDTH_GNN_H3_B2_HIGH}}], doubling again changes the rating by
{{E14_WIDTH_GNN_H3_GAIN}} [{{E14_WIDTH_GNN_H3_LOW}},
{{E14_WIDTH_GNN_H3_HIGH}}], and widening from four to eight changes it by
{{E14_WIDTH_GNN_H3_B8_GAIN}} [{{E14_WIDTH_GNN_H3_B8_LOW}},
{{E14_WIDTH_GNN_H3_B8_HIGH}}]; the widest beams rate above the narrower ones in
a fraction {{E14_WIDTH_GNN_H3_B8_P}} of replicates. At horizon four, beams of
four gain {{E14_WIDTH_GNN_H4_B4_GAIN}} [{{E14_WIDTH_GNN_H4_B4_LOW}},
{{E14_WIDTH_GNN_H4_B4_HIGH}}] over beams of two. One reading of the loss is
that a wider beam lets the plan average weaker continuations into its value:
the agent's own future choices are softened by its precision over them, and
wider reply beams spread probability over less likely replies. E14 does not
test this, because it varies that precision only at beams of two. The flat fourth ply has a classical counterpart in search pathology. On some game trees, deeper minimax search with an imperfect evaluation makes decisions worse [@nau1982investigation]. E14 measures no loss from depth, only no gain, and it isolates no mechanism for either the flat fourth ply or the costly wide beam. Both readings remain hypotheses.

Pooled over the {{E14_POOLED_POINTS}} depth and width configurations, a line
gains {{E14_POOLED_SLOPE}} Elo per decade of positions evaluated
[{{E14_POOLED_SLOPE_LOW}}, {{E14_POOLED_SLOPE_HIGH}}], or
{{E14_POOLED_PER_DOUBLING}} per doubling, with a weighted error of
{{E14_POOLED_RMSE}} Elo. A quadratic in log cost fits the curvature: its
coefficient is {{E14_QUAD_C}} [{{E14_QUAD_C_LOW}}, {{E14_QUAD_C_HIGH}}]
and negative in a fraction {{E14_QUAD_P_NEG}} of replicates, so strength is
concave in log compute over this range (@fig:grid-cost-plane). The highest
rating in the grid belongs to horizon three with beams of two, at
{{E14_CELL_GNN_H3_B2_ELO}} for {{E14_CELL_GNN_H3_B2_EVALS}} positions per
move, against {{E14_CELL_GNN_H4_B4_ELO}} for {{E14_CELL_GNN_H4_B4_EVALS}}
at horizon four with beams of four. Across all {{E14_FRONTIER_OF}} searching
configurations of the full-board model, the Elo-cost frontier runs from the
horizon-one agent through the metareasoning agent
({{E14_FRONTIER_GNN_META_ELO}} for {{E14_FRONTIER_GNN_META_EVALS}}
positions per move) to the horizon-three configurations with beams of two
(@fig:efficiency-frontier). Deciding when to search deeper buys nearly as much
as searching deeper everywhere, at a fraction of the cost. For board-game agents, compute spent on training trades off against compute spent on search at play time [@jones2021scaling]. The frontier here is the corresponding trade at play time alone, between depth, width and selective deepening. Over this range it favours a third ply with narrow beams, or a third ply bought only where it is expected to pay.

![The horizon-and-beam grid on the Elo-cost plane (E14), with every rating refitted jointly with E12: internal Elo against positions evaluated per move (log scale). Horizons are a light-to-dark indigo ramp; horizon three (circles) and horizon four (squares) are each joined across widening beams, with beams labelled at each point; dotted lines join equal beams one ply apart; ringed points lie on the grid's Elo-cost frontier; the dashed curve is the pooled quadratic in log cost. Strength rises steeply to the second ply and flattens after; at horizon three the widest beams rate lowest.](../../output/figures/grid_cost_plane.png){#fig:grid-cost-plane}

![Elo gained by one more ply at equal beams (dark indigo) and by doubled beams at equal horizon (light blue), with 95% bootstrap intervals and the ratio of positions evaluated (E14). No added fourth ply separates from zero; widening the beams at horizon three from four to eight is the one contrast whose interval lies wholly below zero.](../../output/figures/grid_contrasts.png){#fig:grid-contrasts}

![Every searching configuration of the full-board model on the Elo-cost plane (E14), coloured by group with 95% bootstrap intervals; configurations off the frontier are small and faded. The step line is the frontier of configurations that no other beats at equal or lower cost; the metareasoning agent and horizon three with narrow beams lie on it, while deeper or wider configurations to the right buy no more strength.](../../output/figures/efficiency_frontier.png){#fig:efficiency-frontier}

## Candidate Compute–Rating Curves (E15) {#sec:scaling-form}

The strength-against-compute fit of @sec:ratings-compute assumes a straight
line in the logarithm of compute. E15 asks which law the measured ratings
actually support. It compares four candidates on the depth-and-width
configurations (horizons one and two and the grid, {{E15_DW_N}} points) and on
all {{E15_AG_N}} searching configurations of the full-board model. The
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
| Line in $\log N$ | {{E15_FORM_DEPTH_WIDTH_LINEAR_AKAIKE}} | {{E15_FORM_DEPTH_WIDTH_LINEAR_SELECTED}}% | {{E15_FORM_ALL_GNN_LINEAR_AKAIKE}} | {{E15_FORM_ALL_GNN_LINEAR_SELECTED}}% |
| Quadratic in $\log N$ | {{E15_FORM_DEPTH_WIDTH_QUADRATIC_AKAIKE}} | {{E15_FORM_DEPTH_WIDTH_QUADRATIC_SELECTED}}% | {{E15_FORM_ALL_GNN_QUADRATIC_AKAIKE}} | {{E15_FORM_ALL_GNN_QUADRATIC_SELECTED}}% |
| Saturating power law | {{E15_FORM_DEPTH_WIDTH_POWER_AKAIKE}} | {{E15_FORM_DEPTH_WIDTH_POWER_SELECTED}}% | {{E15_FORM_ALL_GNN_POWER_AKAIKE}} | {{E15_FORM_ALL_GNN_POWER_SELECTED}}% |
| Logistic in $\log N$ | {{E15_FORM_DEPTH_WIDTH_LOGISTIC_AKAIKE}} | {{E15_FORM_DEPTH_WIDTH_LOGISTIC_SELECTED}}% | {{E15_FORM_ALL_GNN_LOGISTIC_AKAIKE}} | {{E15_FORM_ALL_GNN_LOGISTIC_SELECTED}}% |

: Four laws of internal Elo against search compute (E15): Akaike weights from
small-sample Akaike information and the share of bootstrap replicates in
which each law has the lowest value, on the depth-and-width configurations
and on every searching configuration. {#tbl:scaling-laws}

The quadratic has the largest primary Akaike weight on both sets, and the
straight line has the smallest weight once all configurations are included.
The fitted quadratic curvature is
{{E15_DW_C}} Elo per squared decade [{{E15_DW_C_LOW}}, {{E15_DW_C_HIGH}}],
negative in every replicate, and its peak falls at {{E15_DW_PEAK}} positions
per move [{{E15_DW_PEAK_LOW}}, {{E15_DW_PEAK_HIGH}}], inside the observed costs
in {{E15_DW_PEAK_INSIDE}}% of replicates. Beyond the peak the quadratic
predicts decline, which these points cannot distinguish from the plateau of
the runner-up, the saturating power law. That law places the asymptote at
{{E15_DW_EINF}} [{{E15_DW_EINF_LOW}}, {{E15_DW_EINF_HIGH}}] with exponent
{{E15_DW_ALPHA}} [{{E15_DW_ALPHA_LOW}}, {{E15_DW_ALPHA_HIGH}}], and the
costliest configuration already realises {{E15_DW_REALISED}}% of its fitted
gain (@fig:scaling-forms).

The quadratic and the power law agree on the marginal value of compute
(@fig:marginal-returns). At the cost of the horizon-one agent a doubling of
positions evaluated is worth {{E15_DW_QPD_H1}} Elo [{{E15_DW_QPD_H1_LOW}},
{{E15_DW_QPD_H1_HIGH}}] under the quadratic; at horizon two
{{E15_DW_QPD_H2}} [{{E15_DW_QPD_H2_LOW}}, {{E15_DW_QPD_H2_HIGH}}]; and at
horizon three {{E15_DW_QPD_H3}} [{{E15_DW_QPD_H3_LOW}}, {{E15_DW_QPD_H3_HIGH}}],
indistinguishable from nothing. The power law gives {{E15_DW_PPD_H1}},
{{E15_DW_PPD_H2}} and {{E15_DW_PPD_H3}} at the same costs. The observed depth
steps sit on these curves: from horizon one to two the measured gain is
{{E15_DW_STEP_H2_OBS}} Elo per doubling against {{E15_DW_STEP_H2_Q}} and
{{E15_DW_STEP_H2_P}} fitted, and from two to three {{E15_DW_STEP_H3_OBS}}
against {{E15_DW_STEP_H3_Q}} and {{E15_DW_STEP_H3_P}}, a larger value than
either law predicts but with an interval wide enough to include both. Under
the power law, ninety per cent of the attainable gain is reached at
{{E15_DW_SAT}} positions per move [{{E15_DW_SAT_LOW}}, {{E15_DW_SAT_HIGH}}];
the upper part of that interval lies beyond the costliest configuration in
{{E15_DW_SAT_BEYOND}}% of replicates and is an extrapolation.

These fits rest on few points whose ratings are correlated through the shared
pool, and no configuration costs between the horizon-one and horizon-two
agents, which is where the laws disagree most: the logistic places its whole
rise in that gap. Configurations in that range, and cheaper ones with learned
evaluations, would tell the laws apart.

```{=latex}
\clearpage
```

![Four laws of internal Elo against positions evaluated per move (log scale), fitted to the depth-and-width configurations (top row) and to every searching configuration (bottom row) (E15). Points are ratings with 95% intervals (indigo: the depth family; grey squares: other configurations); each panel's law is drawn with its 95% bootstrap band and the other laws in light grey; dotted lines mark ninety per cent of a saturating law's fitted gain, and shaded margins lie beyond the observed costs. Each panel reports the law's Akaike weight and the share of replicates selecting it.](../../output/figures/scaling_forms.png){#fig:scaling-forms}

![Marginal value of compute: Elo per doubling of positions evaluated against positions evaluated per move, for each fitted law with its 95% bootstrap band, on the depth-and-width configurations (a) and every searching configuration (b) (E15). Diamonds are the measured depth steps from E14 with their intervals. The quadratic and power laws agree that a doubling is worth tens of Elo at the cost of one ply and close to nothing at the cost of three; the logistic concentrates all of its gain in the cost gap between one and two plies.](../../output/figures/marginal_returns.png){#fig:marginal-returns}

![Model selection among the four laws on the depth-and-width configurations (a) and every searching configuration (b) (E15): Akaike weights with independent and full-covariance noise models, and the share of bootstrap replicates in which each law has the lowest small-sample Akaike information. The quadratic leads on every measure; the straight line loses all support once every configuration is included.](../../output/figures/scaling_selection.png){#fig:scaling-selection}

## Future-Choice Precision and Objective Weighting (E14) {#sec:ratings-dimensions}

The remaining dimensions concern how the plan is scored rather than how far it
looks (@tbl:dimensions; @tbl:sweeps; @fig:dimension-sweeps). Sophisticated planning
[@friston2021sophisticated] evaluates the agent's own future choices as
choices: at each of them the plan expects the agent to pick moves in
proportion to the softmax of their negative expected free energy, with a
declared precision. Setting that precision to zero, so that the agent expects
to choose uniformly among its candidate moves, changes the rating by
{{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM0_GAIN}} Elo
[{{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM0_GAIN_LOW}},
{{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM0_GAIN_HIGH}}], and the non-sophisticated
variant rates higher in a fraction
{{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM0_P}} of replicates. Raising the
precision above its declared value changes nothing measurable. Holding the
opponent-type belief fixed inside the plan, rather than carrying the updates
that hypothetical replies would cause, changes the rating by
{{E14_SWEEP_BELIEF_ANTICIPATION_GNN_H4_STATIC_GAIN}}
[{{E14_SWEEP_BELIEF_ANTICIPATION_GNN_H4_STATIC_GAIN_LOW}},
{{E14_SWEEP_BELIEF_ANTICIPATION_GNN_H4_STATIC_GAIN_HIGH}}], which this pool
cannot distinguish from zero.

The epistemic term has no reliable effect on strength at any weight. With the
information gain about the opponent's type weighted from zero to
{{E14_SWEEP_EPISTEMIC_GNN_H2_EPI64_VALUE}} times its declared value, the best
weight ({{E14_DIM_EPISTEMIC_BEST_VALUE}}) rates
{{E14_SWEEP_EPISTEMIC_GNN_H2_EPI16_GAIN}}
[{{E14_SWEEP_EPISTEMIC_GNN_H2_EPI16_GAIN_LOW}},
{{E14_SWEEP_EPISTEMIC_GNN_H2_EPI16_GAIN_HIGH}}] above the declared model, and
the largest weight changes it by only {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI64_GAIN}}
[{{E14_SWEEP_EPISTEMIC_GNN_H2_EPI64_GAIN_LOW}},
{{E14_SWEEP_EPISTEMIC_GNN_H2_EPI64_GAIN_HIGH}}]. This matches the probing
experiment: the information gain is small next to the pragmatic differences
between moves, so it mostly breaks near-ties, and against the GNN anchors that
make up much of the pool, which behave like none of the declared types,
information about type is likely worth little. This reading has a formal counterpart. Information-based objectives assume that the hypothesis space contains the truth [@mackay1992information], and most anchors lie outside it. The pragmatic
composition behaves similarly. The declared evaluation preference rates lowest
of the four slopes, and a steeper slope rates
{{E14_SWEEP_PRAGMATIC_GNN_H2_LAM1_GAIN}} [{{E14_SWEEP_PRAGMATIC_GNN_H2_LAM1_GAIN_LOW}},
{{E14_SWEEP_PRAGMATIC_GNN_H2_LAM1_GAIN_HIGH}}] higher, a difference the
pool does not resolve. Some configurations rate identically because they
scored the same totals against each anchor, not because they played the same
games; with one game per opening and colour, a pairing's score moves in steps
of half a point out of sixteen.

| Dimension | Declared | Best | Best minus worst | P(> 0) |
|---|---:|---:|---:|---:|
| Planning depth (plies) | {{E14_SWEEP_DEPTH_GNN_H2_VALUE}} | {{E14_DIM_DEPTH_BEST_VALUE}} | {{E14_DIM_DEPTH_RANGE}} [{{E14_DIM_DEPTH_RANGE_LOW}}, {{E14_DIM_DEPTH_RANGE_HIGH}}] | {{E14_DIM_DEPTH_P_RANGE}} |
| Epistemic weight | {{E14_SWEEP_EPISTEMIC_GNN_H2_VALUE}} | {{E14_DIM_EPISTEMIC_BEST_VALUE}} | {{E14_DIM_EPISTEMIC_RANGE}} [{{E14_DIM_EPISTEMIC_RANGE_LOW}}, {{E14_DIM_EPISTEMIC_RANGE_HIGH}}] | {{E14_DIM_EPISTEMIC_P_RANGE}} |
| Evaluation preference (per pawn) | {{E14_SWEEP_PRAGMATIC_GNN_H2_VALUE}} | {{E14_DIM_PRAGMATIC_BEST_VALUE}} | {{E14_DIM_PRAGMATIC_RANGE}} [{{E14_DIM_PRAGMATIC_RANGE_LOW}}, {{E14_DIM_PRAGMATIC_RANGE_HIGH}}] | {{E14_DIM_PRAGMATIC_P_RANGE}} |
| Future-choice precision | {{E14_SWEEP_SOPHISTICATION_GNN_H3_B2_VALUE}} | {{E14_DIM_SOPHISTICATION_BEST_VALUE}} | {{E14_DIM_SOPHISTICATION_RANGE}} [{{E14_DIM_SOPHISTICATION_RANGE_LOW}}, {{E14_DIM_SOPHISTICATION_RANGE_HIGH}}] | {{E14_DIM_SOPHISTICATION_P_RANGE}} |
| Anticipated belief updates | updated | updated | {{E14_DIM_BELIEF_ANTICIPATION_RANGE}} [{{E14_DIM_BELIEF_ANTICIPATION_RANGE_LOW}}, {{E14_DIM_BELIEF_ANTICIPATION_RANGE_HIGH}}] | {{E14_DIM_BELIEF_ANTICIPATION_P_RANGE}} |

: Sensitivity of internal Elo to each model dimension, moved one at a time
around the declared model: the declared and best values, and the Elo
difference between the best and worst swept values with its 95% bootstrap
interval and the share of replicates in which it is positive. {#tbl:dimensions}

| Dimension | Value | Elo | Against declared | P(better) |
|---|---:|---:|---:|---:|
| Epistemic weight | {{E14_SWEEP_EPISTEMIC_GNN_NOEPI_VALUE}} | {{E14_SWEEP_EPISTEMIC_GNN_NOEPI_ELO}} | {{E14_SWEEP_EPISTEMIC_GNN_NOEPI_GAIN}} [{{E14_SWEEP_EPISTEMIC_GNN_NOEPI_GAIN_LOW}}, {{E14_SWEEP_EPISTEMIC_GNN_NOEPI_GAIN_HIGH}}] | {{E14_SWEEP_EPISTEMIC_GNN_NOEPI_P}} |
| | {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI4_VALUE}} | {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI4_ELO}} | {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI4_GAIN}} [{{E14_SWEEP_EPISTEMIC_GNN_H2_EPI4_GAIN_LOW}}, {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI4_GAIN_HIGH}}] | {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI4_P}} |
| | {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI16_VALUE}} | {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI16_ELO}} | {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI16_GAIN}} [{{E14_SWEEP_EPISTEMIC_GNN_H2_EPI16_GAIN_LOW}}, {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI16_GAIN_HIGH}}] | {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI16_P}} |
| | {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI64_VALUE}} | {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI64_ELO}} | {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI64_GAIN}} [{{E14_SWEEP_EPISTEMIC_GNN_H2_EPI64_GAIN_LOW}}, {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI64_GAIN_HIGH}}] | {{E14_SWEEP_EPISTEMIC_GNN_H2_EPI64_P}} |
| Evaluation preference | {{E14_SWEEP_PRAGMATIC_GNN_H2_LAM0_VALUE}} | {{E14_SWEEP_PRAGMATIC_GNN_H2_LAM0_ELO}} | {{E14_SWEEP_PRAGMATIC_GNN_H2_LAM0_GAIN}} [{{E14_SWEEP_PRAGMATIC_GNN_H2_LAM0_GAIN_LOW}}, {{E14_SWEEP_PRAGMATIC_GNN_H2_LAM0_GAIN_HIGH}}] | {{E14_SWEEP_PRAGMATIC_GNN_H2_LAM0_P}} |
| | {{E14_SWEEP_PRAGMATIC_GNN_H2_LAM1_VALUE}} | {{E14_SWEEP_PRAGMATIC_GNN_H2_LAM1_ELO}} | {{E14_SWEEP_PRAGMATIC_GNN_H2_LAM1_GAIN}} [{{E14_SWEEP_PRAGMATIC_GNN_H2_LAM1_GAIN_LOW}}, {{E14_SWEEP_PRAGMATIC_GNN_H2_LAM1_GAIN_HIGH}}] | {{E14_SWEEP_PRAGMATIC_GNN_H2_LAM1_P}} |
| | {{E14_SWEEP_PRAGMATIC_GNN_H2_LAM3_VALUE}} | {{E14_SWEEP_PRAGMATIC_GNN_H2_LAM3_ELO}} | {{E14_SWEEP_PRAGMATIC_GNN_H2_LAM3_GAIN}} [{{E14_SWEEP_PRAGMATIC_GNN_H2_LAM3_GAIN_LOW}}, {{E14_SWEEP_PRAGMATIC_GNN_H2_LAM3_GAIN_HIGH}}] | {{E14_SWEEP_PRAGMATIC_GNN_H2_LAM3_P}} |
| Future-choice precision | {{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM0_VALUE}} | {{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM0_ELO}} | {{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM0_GAIN}} [{{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM0_GAIN_LOW}}, {{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM0_GAIN_HIGH}}] | {{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM0_P}} |
| | {{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM64_VALUE}} | {{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM64_ELO}} | {{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM64_GAIN}} [{{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM64_GAIN_LOW}}, {{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM64_GAIN_HIGH}}] | {{E14_SWEEP_SOPHISTICATION_GNN_H3B2_GAM64_P}} |
| Beliefs held fixed | — | {{E14_SWEEP_BELIEF_ANTICIPATION_GNN_H4_STATIC_ELO}} | {{E14_SWEEP_BELIEF_ANTICIPATION_GNN_H4_STATIC_GAIN}} [{{E14_SWEEP_BELIEF_ANTICIPATION_GNN_H4_STATIC_GAIN_LOW}}, {{E14_SWEEP_BELIEF_ANTICIPATION_GNN_H4_STATIC_GAIN_HIGH}}] | {{E14_SWEEP_BELIEF_ANTICIPATION_GNN_H4_STATIC_P}} |

: Every swept value against the declared model of its dimension: internal Elo,
the difference from the declared configuration with its 95% bootstrap
interval, and the share of replicates in which it rates higher. {#tbl:sweeps}

Ranked by the gap between their best and worst values, the dimensions order as
planning depth ({{E14_DIM_DEPTH_RANGE}} Elo [{{E14_DIM_DEPTH_RANGE_LOW}},
{{E14_DIM_DEPTH_RANGE_HIGH}}]), sophistication
({{E14_DIM_SOPHISTICATION_RANGE}}), epistemic weight
({{E14_DIM_EPISTEMIC_RANGE}}), pragmatic composition
({{E14_DIM_PRAGMATIC_RANGE}}) and anticipated belief updates
({{E14_DIM_BELIEF_ANTICIPATION_RANGE}}) (@fig:dimension-sensitivity). Only
depth's interval excludes zero. In this family, strength is bought by looking
ahead and, less certainly, by planning one's own future choices as choices; how much
the plan values information about the opponent, or how its pragmatic value is
composed, barely matters against this pool.

![Internal Elo along each swept dimension of the generative model (E14), on one shared Elo axis so that effect sizes compare directly: (a) planning depth, (b) the weight of the opponent-type information gain, (c) the slope of the evaluation preference, (d) the precision over the agent's own future choices and (e) whether the plan anticipates its belief updates. Geometric sweeps use log-spaced axes with zero placed one step to the left; open markers are the declared values and lines 95% bootstrap intervals. Only depth moves strength by more than the intervals.](../../output/figures/dimension_sweeps.png){#fig:dimension-sweeps}

![Sensitivity of internal Elo to each model dimension (E14): the difference between the best and worst swept value (light bar and dot) with the 95% bootstrap interval of that one contrast (line), in each dimension's colour. Only planning depth's interval excludes zero; the others are consistent with no effect against this pool.](../../output/figures/dimension_sensitivity.png){#fig:dimension-sensitivity}

## Planning-depth interactions with objective settings (E16) {#sec:interactions}

E14 moved one dimension at a time around the declared horizon-two model, so it
cannot say whether a setting that does nothing at two plies matters at three.
E16 crosses planning horizons one to three with the epistemic weight
$\omega \in \{0, 1, 16\}$ and the evaluation-preference slope
$\lambda \in \{0, 0.3, 3\}$ (beams of four), and horizons three and four with
the precision over the agent's own future choices $\gamma \in \{0, 16\}$
(beams of two). The new cells played {{E16_PROTOCOL_GAMES_N}} games over
{{E16_PROTOCOL_PAIRINGS_N}} pairings under E12's protocol. The epistemic
cells also met the materialist and positional typed opponents, against which
information about type is worth most. All ratings were refitted jointly on
E12, E14 and E16 ({{E16_PROTOCOL_JOINT_GAMES_N}} games), so the declared
players' values differ slightly from those above.

Before the new E16 games, a decision check asked whether each setting can change a
choice at each depth, on {{E16_PROTOCOL_CHECK_POSITIONS_N}} positions from
E12's games ({{E16_PROTOCOL_CHECK_POSITIONS_DEEP_N}} at the deeper horizons).
The checks support three predictions about these planners.

- At horizon one the epistemic weight is {{E16_CHECK_EPISTEMIC_H1_16_STATUS}}.
  The opponent's reply lies outside a one-ply plan, so there is no
  information gain to weight.
- The evaluation slope is {{E16_CHECK_PRAGMATIC_H1_3_STATUS}} at horizon one
  on the checked positions under the stated numerical tie rule. One-ply
  $G$ falls monotonically with the leaf evaluation for any non-negative
  slope. The tested slope changed {{E16_CHECK_PRAGMATIC_H1_3_CHANGED}} of
  {{E16_CHECK_PRAGMATIC_H1_3_POSITIONS}} choices.
- The precision $\gamma$ is {{E16_CHECK_SOPHISTICATION_H2_0_STATUS}} below
  horizon three, where the plan holds no future choice of the agent's own.

Within the crossed design, the inert and order-preserving cells inherit the
declared player's rating without playing games. The resulting horizon-one
contrasts are zero under this design rule. The two-planner decision check
tests selected positions under the recorded numerical tie tolerance. The checks of $\gamma$ below
horizon three test a premise outside that design. At greater depths the
settings can change decisions. Dropping the evaluation preference changes
{{E16_CHECK_PRAGMATIC_H3_0_CHANGED}} of {{E16_CHECK_PRAGMATIC_H3_0_POSITIONS}}
horizon-three choices, and $\gamma = 0$ changes
{{E16_CHECK_SOPHISTICATION_H3_0_CHANGED}} at horizon three and
{{E16_CHECK_SOPHISTICATION_H4_0_CHANGED}} at horizon four.

The contrasts for the played settings remain imprecise
(@fig:interaction-grid). For a setting pair $(a,b)$ at horizon $h$, the
simple effect is $\Delta_h=R(h,a)-R(h,b)$ in internal Elo. The
effect of $\omega = 16$ over $\omega = 0$ is
{{E16_EFFECT_EPISTEMIC_H2_16V0_EST}} [{{E16_EFFECT_EPISTEMIC_H2_16V0_LOW}},
{{E16_EFFECT_EPISTEMIC_H2_16V0_HIGH}}] Elo at horizon two and
{{E16_EFFECT_EPISTEMIC_H3_16V0_EST}} [{{E16_EFFECT_EPISTEMIC_H3_16V0_LOW}},
{{E16_EFFECT_EPISTEMIC_H3_16V0_HIGH}}] at horizon three. The effect of
$\lambda = 3$ over $\lambda = 0$ is {{E16_EFFECT_PRAGMATIC_H2_3V0_EST}}
[{{E16_EFFECT_PRAGMATIC_H2_3V0_LOW}}, {{E16_EFFECT_PRAGMATIC_H2_3V0_HIGH}}]
and {{E16_EFFECT_PRAGMATIC_H3_3V0_EST}} [{{E16_EFFECT_PRAGMATIC_H3_3V0_LOW}},
{{E16_EFFECT_PRAGMATIC_H3_3V0_HIGH}}]. How these effects change between
depths is the difference in differences $\Delta_{h_2}-\Delta_{h_1}$.
The archived pointwise interval includes zero for every case
(@fig:interaction-contrasts). For $\omega$ from horizon two to three it is
{{E16_DID_EPISTEMIC_16V0_H3VH2_EST}} [{{E16_DID_EPISTEMIC_16V0_H3VH2_LOW}},
{{E16_DID_EPISTEMIC_16V0_H3VH2_HIGH}}], and for $\lambda$ it is
{{E16_DID_PRAGMATIC_3V0_H3VH2_EST}} [{{E16_DID_PRAGMATIC_3V0_H3VH2_LOW}},
{{E16_DID_PRAGMATIC_3V0_H3VH2_HIGH}}].

An additive description fits the epistemic and evaluation-slope grids within
the measured uncertainty. Depth carries
{{E16_FIT_EPISTEMIC_DEPTH_SHARE}}% and {{E16_FIT_PRAGMATIC_DEPTH_SHARE}}% of
the between-cell variance. The interaction carries
{{E16_FIT_EPISTEMIC_INT_SHARE}}% and {{E16_FIT_PRAGMATIC_INT_SHARE}}%, less
than the {{E16_FIT_EPISTEMIC_NOISE_SHARE}}% that rating noise alone would
produce, and Wald tests of additivity give $p$ = {{E16_FIT_EPISTEMIC_P}} and
{{E16_FIT_PRAGMATIC_P}}. The lines of @fig:interaction-lines are parallel
within their intervals. The second ply is worth between
{{E16_DEPTH_EPISTEMIC_0_H2VH1_GAIN}} and {{E16_DEPTH_PRAGMATIC_3_H2VH1_GAIN}}
Elo at every setting, each interval excluding zero.

Sophistication shows the same pattern with wider intervals. Expecting to
choose one's own future moves uniformly ($\gamma = 0$) costs
{{E16_GAMMA0_H3_EST}} [{{E16_GAMMA0_H3_LOW}}, {{E16_GAMMA0_H3_HIGH}}] Elo at
horizon three, where the declared precision rates higher in a fraction
{{E16_GAMMA0_H3_P}} of replicates. It costs {{E16_GAMMA0_H4_EST}}
[{{E16_GAMMA0_H4_LOW}}, {{E16_GAMMA0_H4_HIGH}}] at horizon four. The
difference between the two depths is {{E16_GAMMA0_H4_MINUS_H3_EST}}
[{{E16_GAMMA0_H4_MINUS_H3_LOW}}, {{E16_GAMMA0_H4_MINUS_H3_HIGH}}],
{{E16_GAMMA0_H4_MINUS_H3_READING}}.

The archived contrasts span several hundred Elo in many cases. A
nonzero interaction of practical size remains compatible with the data, and
an equivalence claim would require a justified margin and a design that could
resolve it [@lakens2017equivalence]. Depth accounts for most between-cell
variance over the tested settings and their inherited cells.

As an exploratory family-wise check we recompute the contrasts with the
archived joint rating draws kept aligned. Each draw supplies a maximum
absolute standardized deviation across the displayed contrasts. Its
quantile gives a common multiplier of {{ARCH_E16_CRITICAL}} for the
simultaneous intervals (@sec:supp-formalism-contrasts). For the
future-choice precision contrast between horizons three and four, the
pointwise interval above becomes
[{{ARCH_E16_CONTRAST_16V0_H4VH3_LOW}}, {{ARCH_E16_CONTRAST_16V0_H4VH3_HIGH}}] internal Elo.
The simultaneous intervals also all include zero. This comparison
accounts for the recorded family of contrasts and retains the
fixed opening schedule and rating fit of the original bootstrap.

![Internal Elo (random mover = 0) of every planning-horizon by setting cell (E16) for (a) the epistemic weight $\omega$ and (b) the evaluation-preference slope $\lambda$ at beams of four, and (c) the precision $\gamma$ over the agent's own future choices at beams of two, with 95% bootstrap intervals on one colour scale. Declared settings are in bold. Hatched cells inherit the declared player's rating under the sampled decision checks and numerical tie rule. Ratings come from a joint fit of E12, E14 and E16 and are internal to the pool.](../../output/figures/interaction_grid.png){#fig:interaction-grid}

![Interaction plots (E16). Internal Elo against planning horizon, one line per setting of each dimension, with 95% bootstrap intervals. Hollow markers denote cells that inherit the declared player's rating. Parallel lines represent additivity, and the contrasts in @fig:interaction-contrasts quantify the uncertainty about departures from this pattern. Depth explains {{E16_FIT_EPISTEMIC_DEPTH_SHARE}}% ($\omega$) and {{E16_FIT_PRAGMATIC_DEPTH_SHARE}}% ($\lambda$) of the between-cell variance.](../../output/figures/interaction_lines.png){#fig:interaction-lines}

![Planning-depth interactions (E16). Each point gives the change in the high-minus-low setting contrast between two horizons, in internal Elo. Shorter lines show the archived pointwise 95% bootstrap intervals. Wider lines show exploratory simultaneous 95% intervals across the displayed family from aligned rating draws. Filled markers compare adjacent horizons and hollow markers compare horizons one and three. Inherited cells enter the contrasts under the decision-check rule. Every interval includes zero.](../../output/figures/interaction_contrasts.png){#fig:interaction-contrasts}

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
({{E12_ADJUDICATED}} in E12, {{E14_ADJUDICATED}} in E14 and
{{E16_ADJUDICATED}} in E16); E14 moves one dimension at a time, and E16 crosses
three dimensions with depth but cannot resolve interactions smaller than its
wide intervals, nor interactions between two non-depth dimensions; and two deterministic
agents play one game per opening and colour, so intervals describe variation
over the opening suite rather than over repeated play.
