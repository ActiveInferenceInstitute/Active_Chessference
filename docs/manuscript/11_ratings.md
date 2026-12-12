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
the cognition and ablation players meet three anchors, {{E12_PAIRINGS}}
pairings in all. Each pairing plays {{E12_OPENINGS}} fixed openings once with
each colour, so colour is balanced and two deterministic agents play one
distinct game per opening and colour. A game still running {{E12_PLY_CAP}}
plies after its opening is adjudicated on material: a lead of at least
{{E12_MARGIN}} pawns wins and anything less draws. Of the {{E12_GAMES}} games,
{{E12_MATES}} ended in mate, {{E12_STALEMATES}} in stalemate,
{{E12_REPETITIONS}} by repetition and {{E12_ADJUDICATED}} by adjudication.

Ratings are Bradley–Terry strengths [@bradley1952rank] fitted by
minorisation–maximisation [@hunter2004mm] and placed on the logistic Elo scale
[@elo1978rating] with the random mover at zero. One virtual draw per pairing
keeps perfect records finite. Intervals come from {{E12_BOOT}} bootstrap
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
horizon-one agent rates {{E12_GNN_H1_ELO}} [{{E12_GNN_H1_LOW}},
{{E12_GNN_H1_HIGH}}] and the horizon-two agent {{E12_GNN_H2_ELO}}
[{{E12_GNN_H2_LOW}}, {{E12_GNN_H2_HIGH}}], above every baseline and typed
opponent; the typed tactician, the strongest of those, rates
{{E12_TYPED_TACTICIAN_ELO}}. Horizons three and four rate
{{E12_GNN_H3_ELO}} and {{E12_GNN_H4_ELO}}. The metareasoning agent of
@sec:cognition, which compares information and expected correctness cost with
the cost of another search query, has the highest point rating, at
{{E12_GNN_META_ELO}} [{{E12_GNN_META_LOW}}, {{E12_GNN_META_HIGH}}], while
evaluating {{E12_COST_GNN_META_EVALS}} positions per move against
{{E12_COST_GNN_H3_EVALS}} for horizon three. Removing the epistemic term
changes nothing measurable at the declared weight ({{E12_GNN_NOEPI_ELO}} against
{{E12_GNN_H2_ELO}}), as the probing experiment predicts. Neither does replacing
the declared objective with KL risk ({{E12_GNN_KL8_ELO}}), even though that
objective failed to convert won endgames in @sec:fullboard-objective, which
these short games rarely reach. The plan hierarchy costs strength
({{E12_GNN_HIER_ELO}}). The theory-of-mind agent rates {{E12_GNN_TOM_ELO}}.
The cognition and ablation players met only three anchors, so their intervals
are wide and their places relative to horizons three and four are inferred
rather than played. The raw results behind the ladder are in
@fig:score-matrix: every pairing's mean score, and the schedule's structure,
a round robin among the core players and three anchors for the rest.

![Observed scores behind the ladder (E12). Each played cell gives the mean score of the row player against the column player over the fixed openings and both colours. A win is one point and a draw is half a point. The scale is centred at an even score of 0.50, which is printed as a value for played cells. Hatched cells show pairings without games. Players follow the recorded rating order.](../../output/figures/score_matrix.png){#fig:score-matrix}

![Internal Elo ladder of the rated pool (E12). Dots show point ratings and lines show 95% bootstrap intervals from games resampled within pairings, with the random mover fixed at zero. Markers identify baselines, typed opponents, depth configurations, cognition configurations, and ablations. The metareasoning agent has the highest point estimate. The ordering is conditional on this opponent pool and opening schedule.](../../output/figures/elo_ladder.png){#fig:elo-ladder}

![Rated play against search effort (E13 and E14). Panel (a) gives internal Elo against feature evaluations per move for the depth family and the depth-by-width grid, alongside measured search effort. Panel (b) compares the best-minus-worst internal Elo over the values tested for each dimension, with bootstrap intervals. Panel (c) shows the frontier of rated configurations by point estimate and feature-call cost. The random mover is the rating anchor. The frontier describes the sampled configurations and their fixed opponents.](../../output/figures/ga_strength.png){#fig:ga-strength}

## How adjudicated games affect internal ratings {#sec:ratings-adjudication}

The material rule decides how unfinished games contribute to the ratings.
The comparison in @fig:elo-adjudication-sensitivity refits the same pool
under the recorded rule, with capped games scored as draws, and with those
games omitted. Without the
adjudicated games the horizon-two agent rates {{E12_NOADJ_GNN_H2_ELO}} and
the metareasoning agent {{E12_NOADJ_GNN_META_ELO}}. Scoring them all as draws
gives {{E12_ADJDRAW_GNN_H2_ELO}} and {{E12_ADJDRAW_GNN_META_ELO}}.
Metareasoning has the highest point rating under all three treatments.
Some nearby ranks change, including the ordering of the declared horizon-two
and no-epistemic agents. Omitting capped games changes the set of games in
the fit. The refits show how the treatment of unfinished games affects the
recorded comparison.

![Rating sensitivity to material adjudication (E12). Each row gives the internal Elo point rating for one player under the recorded material rule, with every capped game scored as a draw, and with capped games omitted. Rows follow the recorded rating order and every fit anchors the random mover at zero. Connecting lines span the three point estimates. The comparison shows sensitivity to the scoring rule for this schedule.](../../output/figures/elo_adjudication_sensitivity.png){#fig:elo-adjudication-sensitivity}

## Internal strength against search effort {#sec:ratings-compute}

Across the depth family, internal Elo grows with the logarithm of the positions
evaluated per move (@fig:elo-scaling). A weighted line gains
{{E13_DEPTH_SLOPE}} Elo per decade [{{E13_DEPTH_SLOPE_LOW}},
{{E13_DEPTH_SLOPE_HIGH}}], or {{E13_DEPTH_PER_DOUBLING}} per doubling
[{{E13_DEPTH_PER_DOUBLING_LOW}}, {{E13_DEPTH_PER_DOUBLING_HIGH}}], and
{{E13_PER_PLY}} per ply of horizon [{{E13_PER_PLY_LOW}}, {{E13_PER_PLY_HIGH}}].
Against wall time the slope is {{E13_TIME_SLOPE}} Elo per decade. Over all
{{E13_ALL_POINTS}} GNN configurations, the cognition and ablation agents
included, the slope is {{E13_ALL_SLOPE}} [{{E13_ALL_SLOPE_LOW}},
{{E13_ALL_SLOPE_HIGH}}] with a weighted error of {{E13_ALL_RMSE}} Elo.

The line hides diminishing returns. The second ply gains {{E13_STEP_GNN_H2_GAIN}}
Elo [{{E13_STEP_GNN_H2_LOW}}, {{E13_STEP_GNN_H2_HIGH}}] for {{E13_STEP_GNN_H2_COST}}
times the positions, {{E13_STEP_GNN_H2_PER_DOUBLING}} Elo per doubling. The
third gains {{E13_STEP_GNN_H3_GAIN}} [{{E13_STEP_GNN_H3_LOW}},
{{E13_STEP_GNN_H3_HIGH}}] for {{E13_STEP_GNN_H3_COST}} times the positions,
{{E13_STEP_GNN_H3_PER_DOUBLING}} per doubling, smaller than the second ply's
rate in a fraction {{E13_STEP_GNN_H3_P_SMALLER}} of bootstrap replicates. The
fourth gains {{E13_STEP_GNN_H4_GAIN}} [{{E13_STEP_GNN_H4_LOW}},
{{E13_STEP_GNN_H4_HIGH}}] for only {{E13_STEP_GNN_H4_COST}} times the
positions, because the depth family narrows its beams as it deepens: horizon
four keeps two candidate moves and two replies where horizon three keeps four
of each. Head to head, horizon two scored {{E13_H2H_GNN_H2_SCORE}} of
{{E13_H2H_GNN_H2_GAMES}} against horizon one, horizon three
{{E13_H2H_GNN_H3_SCORE}} against horizon two, and horizon four
{{E13_H2H_GNN_H4_SCORE}} against horizon three. The beam recursion of
@sec:complexity predicts the measured cost of these players closely: for
horizon three it gives {{E13_BEAM_MODEL_GNN_H3_N}} positions per move against
{{E13_BEAM_MEASURED_GNN_H3_N}} measured, and for horizon four
{{E13_BEAM_MODEL_GNN_H4_N}} against {{E13_BEAM_MEASURED_GNN_H4_N}}.

![Internal Elo against positions evaluated per agent move (log scale) for every GNN player (E13). The depth family (indigo) carries a weighted linear fit with its 95% bootstrap band and a step line through its horizons; other players are drawn in their group colour and marker. The step line shows the concavity the linear fit averages over: the second ply buys most of the gain and later plies little.](../../output/figures/elo_scaling.png){#fig:elo-scaling}
