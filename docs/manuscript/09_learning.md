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
{{E10_MAT3_MEAN}}, and for a positional player with true $\beta = 1$
{{E10_POS1_MEAN}}. The 95% bootstrap intervals covered the true value less
often than nominal: in {{E10_COV_MAT1}}, {{E10_COV_MAT3}}, {{E10_COV_POS1}} and
{{E10_COV_POS3}} replicates for the four configurations
(@fig:beta-recovery). Game-level bootstraps
over 12-game corpora are narrow. We report this as a limitation
rather than adjusting the intervals. In the matched synthetic evaluation,
top-label calibration summaries improve at the later checkpoints as the
posterior concentrates. Sample sizes and the known generating types
limit how far that pattern carries. After fifteen observed opponent moves its accuracy
is {{E10_ACC_LATE}} and its expected calibration error {{E10_ECE_LATE}}; after
one move these are {{E10_ACC_EARLY}} and {{E10_ECE_EARLY}} (@fig:reliability).

![Recovery of the opponent precision $\beta$ (M12, E10): the maximum-likelihood estimate (dot) and 95% game-level bootstrap interval (line) for each replicate corpus of synthetic games, for materialist and positional opponents at two true precisions (dashed). Estimates centre on the truth; the intervals are too narrow to cover it at the nominal rate. Synthetic opponents of known type, not human games.](../../output/figures/e10_beta_recovery.png){#fig:beta-recovery}

![Calibration of the opponent-type posterior on synthetic games (E10), after one, three, five, ten and fifteen observed opponent moves (panels): the observed frequency of the predicted type against the predicted probability, marker area proportional to the games in each bin, expected calibration error in each panel title. The dashed diagonal is perfect calibration; sparse bins account for most of the scatter early in the game.](../../output/figures/e10_reliability.png){#fig:reliability}

## Testing the shared planner in Gardner minichess (M1) {#gardner-minichess-m1}

To test reuse of the planning recursion under a different board and action
set, a generic $W \times H$ rules engine plays Gardner's 5×5 minichess under the rules
of @mhalla2013gardner, who weakly solved the game as a draw. Configured as
8×8, the engine agrees with the standard oracle's legal moves on sampled
positions. Its perft counts from the Gardner start position (depths 1–4:
{{E1M_PERFT_1}}, {{E1M_PERFT_2}}, {{E1M_PERFT_3}}, {{E1M_PERFT_4}}) are
self-computed and reproduced by an independent brute-force generator; we found
no published reference. A board-generic planner runs the same EFE recursion as
the full-board planner and reproduces the tested full-board decisions when
given the same rules and configuration. Gardner uses its own board
declaration and legal moves. The shared component is the recursion, with
separate validation under each ruleset. Against the baselines the minichess agent won
{{E1M_RANDOM_WINS}} of {{E1M_GAMES}} games against a random mover and
{{E1M_GREEDY_WINS}} of {{E1M_GAMES}} against the greedy material player, with
{{E1M_ILLEGAL}} illegal moves.
