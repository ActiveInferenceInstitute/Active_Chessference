# Figures

Figures are registered in `gnn_chess.viz.fig_*` modules (see
`gnn_chess/viz/figures.py`) and built by one command:

```bash
uv run --locked --no-sync python scripts/make_figures.py                 # all
uv run --locked --no-sync python scripts/make_figures.py --only factor_graph
```

The [generated PNGs](../output/figures/) use the paths and SHA-256 digests in the
[build manifest](../output/figures/manifest.json). The [manuscript registry](manuscript/figures.json)
maps paper labels to filenames and alternative text. The [render registry](../output/figures/figure_registry.json)
projects that metadata into the locked renderer. Builders use fixed seeds and
showcase positions. The PNGs carry no software stamp, and `tests/test_figures.py`
checks byte-identical rebuilding for the fast figures. Builders use
`output/results.json`, declared model data or the separately generated
[archived analysis](../output/archived_analysis.json) as indicated below.

House style lives in `gnn_chess/viz/style.py` and is applied by `pyplot()`:
DejaVu Sans with a default label size of 8.5 pt at native size. Dense plates
use smaller labels where needed. `FULL_WIDTH` is 7 in and `NARROW_WIDTH` is
for a small single panel. The style resets Matplotlib defaults and uses light
gridlines, bold panel letters (`style.panel`) and
point estimates drawn as markers on thin interval lines
(`style.point_interval`). The print palette uses charcoal for the depth
family, grey for reference values and a bright red `ACCENT` for the chosen
move. Dark red marks information gain and dark grey marks expected cost.
A darker cell means more probability on a fixed grey scale. Signed weights
cross from red through white at zero to charcoal. The model explorer samples
the same colour maps as the printed matrices.

## Core figures (`gnn_chess.viz.fig_core`)

| Name | Caption | Source |
|---|---|---|
| `hexapawn_results` | Hexapawn exact agents (M0): win rates against uniform and perfect opponents (E1). | E1 in `output/results.json`, else a 50-game run |
| `opponent_posteriors` | Opponent-type posterior after each observed move, one seeded 40-ply game against each synthetic type (M6). | seeded games, `TypedOpponent(seed=100)` |
| `efe_decomposition` | EFE decomposition of the top eight moves in three showcase positions, as differences from the chosen move. | horizon-2 planner |
| `board_arrows` | The five lowest-G moves drawn on the board, ranked by G, with the chosen move in bright red. | horizon-2 planner |
| `hexapawn_policy` | Exact Hexapawn policy: G for every Black decision state and legal-move slot at the first step. | `hexapawn_m0_black` exact plan |
| `factor_graph` | The full-board GNN document's variables and connections, with the 64 square factors grouped. | parsed `full_board_m5.gnn.md` |
| `graphical_abstract` | Graphical abstract: oracle-constrained candidates, EFE decomposition and Bayesian opponent inference. | the three panels above |

The decomposition charts plot differences from the chosen move. Absolute
expected costs are nearly equal across candidates (about 15 nats in the
opening), so the differences are what explain a choice: ΔG = Δ expected
cost − Δ epistemic + Δ future.

The showcase positions are the start position,
`rnb1kbnr/pppp1ppp/8/4p1q1/3P4/2N5/PPP1PPPP/R1BQKBNR w KQkq - 0 3` (queen en
prise) and `6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1` (mate in one).

## Exact endgame figures (`gnn_chess.viz.fig_endgames`)

| Name | What it shows | Evidence |
|---|---|---|
| `endgame_dtm_histograms` | Distance to mate in canonical won White-to-move positions in KQK, KRK and KPK. | Digest-pinned endgame tablebases |
| `endgame_mate_failures` | Failure to mate against the optimal defender by assumed defender, horizon and precision. | E3 in `output/results.json` |

## Cognition figures (`gnn_chess.viz.fig_cognition`)

| Name | What it shows | Evidence |
|---|---|---|
| `e04_metareasoning` | Agreement with the deep choice and mean compute time per move. | E4 in `output/results.json` |
| `e06_probing` | Type-entropy drop and time to identify with and without the epistemic term. | E6 in `output/results.json` |
| `e07_plan_trace` | Level-3 plan beliefs over time in the first hierarchical game. | E7 in `output/results.json` |

## Hidden-state figures (`gnn_chess.viz.fig_hidden`)

| Name | What it shows | Evidence |
|---|---|---|
| `kriegspiel_belief` | Exact belief over the hidden king during a seeded blind KRK game. | M9 referee and belief replay |
| `perception_e9` | Legal-reply identification and opponent typing from noisy board readings. | E9 in `output/results.json`, with a seeded fallback when absent |

## Learning figures (`gnn_chess.viz.fig_learning`)

| Name | What it shows | Evidence |
|---|---|---|
| `e10_beta_recovery` | Maximum-likelihood estimates of opponent precision with game-level bootstrap intervals. | E10 in `output/results.json` |
| `e10_reliability` | Reliability of the opponent-type posterior by number of moves observed. | E10 in `output/results.json` |
| `e10_habit_recovery` | Opening-habit recovery by a Dirichlet posterior. | E10 in `output/results.json` |

## Rating and scaling figures (`gnn_chess.viz.fig_ratings`)

These build only when E12 and E13 are recorded in `output/results.json`; see
[ratings.md](ratings.md).

| Name | Caption | Source |
|---|---|---|
| `elo_ladder` | Internal Elo ladder with 95% bootstrap intervals (E12). | E12 |
| `elo_adjudication_sensitivity` | Point ratings under the recorded material rule, scoring adjudicated games as draws, and omitting them. The connectors show the range of three fits. | E12 sensitivity, with random mover fixed to zero |
| `score_matrix` | Observed pairwise scores and game counts. Hatched cells with a dash were never paired. A printed 0.50 is an even observed mean. | E12 |
| `elo_scaling` | Internal Elo against positions evaluated per move, with the depth-family fit and its bootstrap band (E13). | E13 and `output/tournament/bootstrap.json` |
| `cost_growth` | Positions evaluated per move against horizon: measured and the analytic beam model (E13). | E13 |

## Complexity figures (`gnn_chess.viz.fig_complexity`)

Built from C1 in `output/results.json`; see [complexity.md](complexity.md).

| Name | Caption | Source |
|---|---|---|
| `complexity_ladder` | Orders of magnitude of every state space, table, tensor and game tree, measured, computed or cited (C1). | C1 |
| `complexity_branching` | Branching-factor and game-length distributions; the rules oracle and python-chess coincide (C1). | C1 |
| `complexity_planner` | Positions evaluated per decision against planning horizon, measured and modelled (C1). | C1 |
| `complexity_estimator` | The pinned GNN resource estimator next to exact accounting per packaged model (C1). | C1 |

## Model-dimension figures (`gnn_chess.viz.fig_dimensions`)

Built from E14 in `output/results.json`; see [dimensions.md](dimensions.md).

| Name | Caption | Source |
|---|---|---|
| `dimension_sweeps` | Internal Elo along each swept model dimension, the declared value marked, on one shared Elo axis (E14). | E14 |
| `dimension_sensitivity` | Elo difference between the best and worst swept value of each model dimension, with bootstrap intervals (E14). | E14 |
| `efficiency_frontier` | Every searching GNN configuration on the Elo–cost plane, with the frontier of those no other beats at equal or lower cost (E14). | E14 |
| `grid_cost_plane` | Internal Elo against positions evaluated per move for the horizon × beam grid, with the frontier and the pooled fit (E14). | E14 |
| `grid_contrasts` | Elo gained by one more ply at equal beams and by doubled beams at equal horizon (E14). | E14 |

## Probing figures (`gnn_chess.viz.fig_probing`)

Built from E17 in `output/results.json`; see [probing.md](probing.md). The
shrinkage axis uses positions `−log10(1 − s)` and labels the original
shrinkage values. On a logarithmic vertical axis, a power law in the remaining
separation `1 − s` is a straight line. The trend slopes in the receipt are
fitted against `s` itself.
Epistemic quantities are dark red and pragmatic costs dark grey; `ω = 0` is grey.

| Name | Caption | Source |
|---|---|---|
| `probing_distinguishability` | E17: (a) distinguishability of the opponent types against the shrinkage s of their weights toward the mean, in nats per opponent reply on a log scale: the mean Jensen-Shannon divergence between the three typed hypotheses (black), the information a reply carries about the type under a uniform prior on them (dark red) and the probing headroom, the most informative agent move's information minus the average move's (dotted), over 64 fixed positions; (b) the true type's mean posterior probability after each opponent move (0 to 20; the prior is 0.25) for ω = 0 (dashed grey) and ω = 16 (solid dark red) at each s, with 95% bootstrap bands; (c) and (d) the paired benefit of ω = 1, 4, 16 over ω = 0 in the truth's posterior after 10 opponent moves and in score (points per game), with 95% bootstrap intervals. The s axis is spaced by log(1 - s); 96 games per (s, ω). | E17 |
| `probing_cost` | E17: what weighting the information gain costs against the shrinkage s of the type weights (axis spaced by log(1 - s)): (a) the percentage of decisions where ω = 1, 4, 16 chose differently from ω = 0 on the same evaluations; (b) the expected cost paid (dark grey) and (c) the information about the type bought (dark red), in nats per decision; means over 96 games per (s, ω) with 95% bootstrap intervals. | E17 |
| `probing_archived_scores` | Descriptive paired changes in Brier score, log loss and game score for ω = 16 minus ω = 0, plus reach-ten counts by condition. Forecast scoring uses ten opponent replies with carry-forward after early endings and 96 pairs per shrinkage. | Archived E17 analysis |

## Interaction figures (`gnn_chess.viz.fig_interactions`)

Built from E16 in `output/results.json`; see [interactions.md](interactions.md).
Structural alias cells inherit the declared player's rating because changing
the setting changes no decision at that horizon. They are drawn hatched or hollow.

| Name | Caption | Source |
|---|---|---|
| `interaction_grid` | Internal Elo (random mover = 0) of every planning-horizon × setting cell for epistemic weight ω (beams 4/4), evaluation-preference slope λ (beams 4/4) and future-choice precision γ (beams 2/2), with 95% bootstrap intervals on one colour scale; declared settings in bold; hatched cells are degenerate (E16). | E16 |
| `interaction_lines` | Internal Elo against planning horizon, one line per setting of each dimension, with 95% bootstrap intervals; parallel lines mean the dimension's effect does not depend on depth (E16). | E16 |
| `interaction_contrasts` | The change in the high-minus-low setting effect from a shallower to a deeper horizon, in internal Elo. Solid intervals are pointwise, dashed intervals are simultaneous across the ten declared contrasts, filled markers are adjacent horizons and hollow markers are extreme horizons. | E16 and archived joint bootstrap draws |

## Scaling-law figures (`gnn_chess.viz.fig_scaling`)

Built from E15 and E14 in `output/results.json`. The bootstrap bands are refitted
from E14's joint replicates with the function E15's analysis uses, so a drawn
band is the band analysed; see [scaling.md](scaling.md).

| Name | Caption | Source |
|---|---|---|
| `scaling_forms` | Internal Elo against positions evaluated per move: each candidate law (columns) on each configuration set (rows) with its 95% bootstrap band, Akaike weight w and the share of bootstrap replicates in which it has the lowest AICc; the other laws in grey, the 90% point of each saturating law dotted, costs beyond the observed range shaded (E15). | E15, E14 and `output/tournament/dimension_bootstrap.json` |
| `marginal_returns` | Marginal Elo per doubling of positions evaluated implied by the laws with Akaike weight of at least 0.1, with 95% bootstrap bands, beside E14's observed depth steps (E15). | E15, E14 and `output/tournament/dimension_bootstrap.json` |
| `scaling_selection` | Akaike weight, full-covariance Akaike weight and bootstrap selection frequency of each candidate law, on both configuration sets (E15). | E15 |

## Matrix heatmaps (`gnn_chess.viz.fig_matrices`)

Each packaged model has a tensor inventory, spread across multiple figures for
dense declarations. Lettered panels use the GNN name and declared shape. Axes
use the document’s state, observation and action values from ChessBinding
lists or `{…}` sets in variable comments, and indices otherwise. Values come
from the parsed document and digest-pinned sidecars, with the derived or
position-dependent cases below. The supplement records panel order and parts.
Numeric cell labels
use 8.5 pt when their measured width and height fit the declared grid. Compact
labels remain on dense plates, with exact values and named axes also available
in the [interactive model explorer](../output/web/model_explorer.html).
Conventions:

- Probability tensors (likelihoods, transitions, priors, habits, probability
  scalars) share one sequential map fixed to 0–1 (`style.PROBABILITY_CMAP`,
  one shared colour bar); preferences, weights and other signed tensors use a
  diverging map centred at zero; other non-negative tensors (precisions,
  bounds) a separate sequential map from zero. Short vectors and small or
  graded matrices print their values; `[1]` scalars are printed in a box.
- 3-D tensors are read in the document's `b_tensor_order` as
  `B[next, previous, slice]`; every slice is drawn when there are at most four
  (the slice variable, an action or a conditioning factor, is named in the
  panel title), otherwise the first four and the sum over the last axis.
- Tensors without inline values (oracle-defined, dynamic `num_legal_moves`
  dimensions, or derived from a sidecar) are listed in a note. For the T-B
  endgames the sidecar behind `B_f0` is summarised in panels labelled
  "sidecar summary": mean moves to mate of won White-to-move positions by
  Black king square × White piece square (averaged over the White king), the
  share won (KPK, the only one with drawn White-to-move positions), mean moves
  to mate by defending-king square, and the share of non-terminal states in
  which each legal-move slot is legal (other slots lead to FORFEIT).
- The Kriegspiel (M9) tensors that are recomputed from the observed White
  king and rook squares (`A_m0`, `A_m1`, `A_m4`, `A_m5`, `B_f0`, `B_white`,
  `D_f0`) are drawn *at position*: evaluated by the model code
  (`gnn_chess.kriegspiel.tensors`) with White's king on b8 and rook on g1,
  the start of E8's first game (seed 2000, FEN `1K2k3/8/8/8/8/8/8/6R1 w - - 0 1`),
  and titled "at position Kb8 Rg1". Columns for squares where the Black king
  cannot stand are left blank; `B_white` takes one panel for the king and one
  for the rook.
- A model whose panels cannot fit one page at legible cell sizes is split into
  balanced parts (`matrices_<model>_part1.png`, `_part2.png`), lettered
  continuously.

`fig_matrices.inventory()` lists every declared tensor of every model with its
file, panel letters, declared shape, kind (probability, preference, weight,
other) and how it is drawn (full, slices, summary, at position, not drawn);
the supplement captions are generated from it. `fig_matrices.tensor_views` and
`fig_matrices.endgame_summaries` return the arrays and named axes behind the
panels.

The [model explorer](../output/web/model_explorer.html)
(`output/web/model_explorer.html`) shows the same arrays interactively and
offline: one page per packaged model with its family, tier, digest and parser,
its variables, connections and factor graph, and every declared tensor as a
heatmap with the document's axis names, the exact value of each cell on hover
or by keyboard, every slice of a 3-D tensor, and the colour scales above.
Tensors declared without inline values are listed with the inventory's reason.
`scripts/explorer/build_models.py` writes it byte-deterministically, and its
`--check` mode runs in `./run.sh docs`.

| Name | Model | Files |
|---|---|---|
| `matrices_endgame_kpk_m2` | KPvK exact endgame (M2): C_m1, E, gamma; sidecar summaries for B_f0 | one page |
| `matrices_endgame_krk_m3` | KRvK exact endgame (M3): as M2 | one page |
| `matrices_endgame_kqk_m4` | KQvK exact endgame (M4): as M2 | one page |
| `matrices_eval_uncertainty_m7` | Evaluation-uncertainty metareasoning (M7): A, B slices, C, D, gap thresholds | one page |
| `matrices_full_board_m5` | Full board (M5+M6): A_sq, A_m64–A_m69, B_f68, B_f69, C_m69, C_m70, eval_bins, D_f68, beta_opp, W_opp, W_eval, scalars | `_part1`, `_part2` |
| `matrices_hexapawn_m0_black` | Hexapawn, Black (M0): the 40-state A, B (four slots), C, D, E | one page |
| `matrices_hexapawn_m0_white` | Hexapawn, White (M0): the 36-state A, B (four slots), C, D, E | one page |
| `matrices_hierarchical_m8` | Hierarchical plans (M8): A, B_f0 by plan, B_f1 by plan choice, C, D, E, W_plan | one page |
| `matrices_kriegspiel_krk_m9` | Blind KRK Kriegspiel (M9): A_m2, A_m3, C_m0, C_m1, C_m4, C_m5, p_capture; at position Kb8 Rg1: A_m0 (four of its 19 attempt slices and their sum), A_m1, A_m4, A_m5, B_f0, B_white, D_f0 | `_part1`–`_part3` |
| `matrices_learning_m12` | Learning from games (M12): W_opp, D_f0, beta_prior, beta_bounds, e_alpha | one page |
| `matrices_minichess_gardner_m1` | Gardner minichess (M1): the full-board set on 5×5 | one page |
| `matrices_multiagent_m11` | Multi-agent with a mirror type (M11): the full-board set with five types | `_part1`, `_part2` |
| `matrices_perception_m10` | Perception (M10): the full-board set with the camera confusion matrix A_sq | `_part1`, `_part2` |
| `matrices_strategic_regime` | SPEC Appendix A strategic exemplar: A, B (three actions), C, D, E | one page |

## Cover and graphical abstract (`gnn_chess.viz.fig_cover`)

Front matter opens with a cover and four graphical abstracts. The
[reading guide](manuscript/README.md) connects each page to the experiments.
The cover is 7.0 × 5.4 in and
each plate is 7.0 × 7.0 in at 300 dpi.

| Name | What it shows | Evidence |
|---|---|---|
| `cover` | Observed rule state, legal candidates, opponent-belief update, and the selected move’s conditional forecast. | [Worked decision receipt](../output/figures/cover_receipt.json) from a seeded tactician replay |
| `ga_models` | Chess as a family of executable GNN documents. | M and C1, the parser pin, packaged models and sidecars |
| `ga_agent` | The declared two-ply choice and a separate three-ply planning trace at the same position. | M and E5, declared decision and seeded replay |
| `ga_probing` | Reply separation on fixed positions and posterior contrasts across paired games. | E17, shrinkage grid and paired bootstrap intervals |
| `ga_strength` | What planning costs and what it buys. | C1, E13 and E14 |

The example is the declared agent’s third decision, at ply four of a seeded
game against the tactician. The board shows its selected move, Qe5. The three
bars show its win, draw and loss forecasts under its current belief about the
opponent. The model and agent plates then expand the generative declarations
and the calculation behind the choice.

`ga_agent` traces the same choice through a horizon-3 plan with beams of two
(`plan_trace`): the two most likely replies under the type mixture, the Bayes
update each causes, and the agent's continuations softened by its precision.
The trace re-walks the planner's recursion with the planner's own methods and
fails unless it reproduces the planner's information gain and continuation
value. Each measured quantity on these five images is read from `output/results.json` or
computed from the packaged models and the planner when the figure is built;
`tests/test_fig_cover.py` checks the sizes, byte-determinism, that the headline
numbers follow the receipt, and the trace. The probing figure joins the
fixed-position and paired-game results by shrinkage. The two designs share
the grid while their sampling units differ. [The E17 checks](../tests/test_probing_plate.py)
exercise the join, the plotted estimates and the digest of every opening image.

## Figure files and manuscript labels

The manuscript labels open the matching figures in the combined HTML reader. Companion images also have direct PNG links.

| Build ID | Manuscript label or companion | PNG |
|---|---|---|
| `board_arrows` | Worked-position board | [`board_arrows.png`](../output/figures/board_arrows.png) |
| `complexity_branching` | [`fig:complexity-branching`](../output/web/index.html#fig:complexity-branching) | [`complexity_branching.png`](../output/figures/complexity_branching.png) |
| `complexity_estimator` | [`fig:complexity-estimator`](../output/web/index.html#fig:complexity-estimator) | [`complexity_estimator.png`](../output/figures/complexity_estimator.png) |
| `complexity_ladder` | [`fig:complexity-ladder`](../output/web/index.html#fig:complexity-ladder) | [`complexity_ladder.png`](../output/figures/complexity_ladder.png) |
| `complexity_planner` | [`fig:complexity-planner`](../output/web/index.html#fig:complexity-planner) | [`complexity_planner.png`](../output/figures/complexity_planner.png) |
| `cost_growth` | Alternative compute view | [`cost_growth.png`](../output/figures/cost_growth.png) |
| `cover` | [Publication cover](../output/web/index.html#paper-cover) | [`cover.png`](../output/figures/cover.png) |
| `dimension_sensitivity` | [`fig:dimension-sensitivity`](../output/web/index.html#fig:dimension-sensitivity) | [`dimension_sensitivity.png`](../output/figures/dimension_sensitivity.png) |
| `dimension_sweeps` | [`fig:dimension-sweeps`](../output/web/index.html#fig:dimension-sweeps) | [`dimension_sweeps.png`](../output/figures/dimension_sweeps.png) |
| `e04_metareasoning` | [`fig:metareasoning`](../output/web/index.html#fig:metareasoning) | [`e04_metareasoning.png`](../output/figures/e04_metareasoning.png) |
| `e06_probing` | [`fig:probing`](../output/web/index.html#fig:probing) | [`e06_probing.png`](../output/figures/e06_probing.png) |
| `e07_plan_trace` | [`fig:plan-trace`](../output/web/index.html#fig:plan-trace) | [`e07_plan_trace.png`](../output/figures/e07_plan_trace.png) |
| `e10_beta_recovery` | [`fig:beta-recovery`](../output/web/index.html#fig:beta-recovery) | [`e10_beta_recovery.png`](../output/figures/e10_beta_recovery.png) |
| `e10_habit_recovery` | Additional learning diagnostic | [`e10_habit_recovery.png`](../output/figures/e10_habit_recovery.png) |
| `e10_reliability` | [`fig:reliability`](../output/web/index.html#fig:reliability) | [`e10_reliability.png`](../output/figures/e10_reliability.png) |
| `efe_decomposition` | [`fig:decomposition`](../output/web/index.html#fig:decomposition) | [`efe_decomposition.png`](../output/figures/efe_decomposition.png) |
| `efficiency_frontier` | [`fig:efficiency-frontier`](../output/web/index.html#fig:efficiency-frontier) | [`efficiency_frontier.png`](../output/figures/efficiency_frontier.png) |
| `elo_adjudication_sensitivity` | [`fig:elo-adjudication-sensitivity`](../output/web/index.html#fig:elo-adjudication-sensitivity) | [`elo_adjudication_sensitivity.png`](../output/figures/elo_adjudication_sensitivity.png) |
| `elo_ladder` | [`fig:elo-ladder`](../output/web/index.html#fig:elo-ladder) | [`elo_ladder.png`](../output/figures/elo_ladder.png) |
| `elo_scaling` | [`fig:elo-scaling`](../output/web/index.html#fig:elo-scaling) | [`elo_scaling.png`](../output/figures/elo_scaling.png) |
| `endgame_dtm_histograms` | [`fig:endgame-dtm`](../output/web/index.html#fig:endgame-dtm) | [`endgame_dtm_histograms.png`](../output/figures/endgame_dtm_histograms.png) |
| `endgame_mate_failures` | [`fig:endgame-failures`](../output/web/index.html#fig:endgame-failures) | [`endgame_mate_failures.png`](../output/figures/endgame_mate_failures.png) |
| `factor_graph` | [`fig:factor-graph`](../output/web/index.html#fig:factor-graph) | [`factor_graph.png`](../output/figures/factor_graph.png) |
| `ga_agent` | [`fig:ga-agent`](../output/web/index.html#fig:ga-agent) | [`ga_agent.png`](../output/figures/ga_agent.png) |
| `ga_models` | [`fig:ga-models`](../output/web/index.html#fig:ga-models) | [`ga_models.png`](../output/figures/ga_models.png) |
| `ga_probing` | [`fig:ga-probing`](../output/web/index.html#fig:ga-probing) | [`ga_probing.png`](../output/figures/ga_probing.png) |
| `ga_strength` | [`fig:ga-strength`](../output/web/index.html#fig:ga-strength) | [`ga_strength.png`](../output/figures/ga_strength.png) |
| `graphical_abstract` | Standalone three-panel summary | [`graphical_abstract.png`](../output/figures/graphical_abstract.png) |
| `grid_contrasts` | [`fig:grid-contrasts`](../output/web/index.html#fig:grid-contrasts) | [`grid_contrasts.png`](../output/figures/grid_contrasts.png) |
| `grid_cost_plane` | [`fig:grid-cost-plane`](../output/web/index.html#fig:grid-cost-plane) | [`grid_cost_plane.png`](../output/figures/grid_cost_plane.png) |
| `hexapawn_policy` | [`fig:hexapawn-policy`](../output/web/index.html#fig:hexapawn-policy) | [`hexapawn_policy.png`](../output/figures/hexapawn_policy.png) |
| `hexapawn_results` | [`fig:hexapawn`](../output/web/index.html#fig:hexapawn) | [`hexapawn_results.png`](../output/figures/hexapawn_results.png) |
| `interaction_contrasts` | [`fig:interaction-contrasts`](../output/web/index.html#fig:interaction-contrasts) | [`interaction_contrasts.png`](../output/figures/interaction_contrasts.png) |
| `interaction_grid` | [`fig:interaction-grid`](../output/web/index.html#fig:interaction-grid) | [`interaction_grid.png`](../output/figures/interaction_grid.png) |
| `interaction_lines` | [`fig:interaction-lines`](../output/web/index.html#fig:interaction-lines) | [`interaction_lines.png`](../output/figures/interaction_lines.png) |
| `kriegspiel_belief` | [`fig:kriegspiel`](../output/web/index.html#fig:kriegspiel) | [`kriegspiel_belief.png`](../output/figures/kriegspiel_belief.png) |
| `marginal_returns` | [`fig:marginal-returns`](../output/web/index.html#fig:marginal-returns) | [`marginal_returns.png`](../output/figures/marginal_returns.png) |
| `matrices_endgame_kpk_m2` | [`fig:matrices-endgame-kpk-m2`](../output/web/index.html#fig:matrices-endgame-kpk-m2) | [`matrices_endgame_kpk_m2.png`](../output/figures/matrices_endgame_kpk_m2.png) |
| `matrices_endgame_kqk_m4` | [`fig:matrices-endgame-kqk-m4`](../output/web/index.html#fig:matrices-endgame-kqk-m4) | [`matrices_endgame_kqk_m4.png`](../output/figures/matrices_endgame_kqk_m4.png) |
| `matrices_endgame_krk_m3` | [`fig:matrices-endgame-krk-m3`](../output/web/index.html#fig:matrices-endgame-krk-m3) | [`matrices_endgame_krk_m3.png`](../output/figures/matrices_endgame_krk_m3.png) |
| `matrices_eval_uncertainty_m7` | [`fig:matrices-eval-uncertainty-m7`](../output/web/index.html#fig:matrices-eval-uncertainty-m7) | [`matrices_eval_uncertainty_m7.png`](../output/figures/matrices_eval_uncertainty_m7.png) |
| `matrices_full_board_m5` | [`fig:matrices-full-board-m5-part1`](../output/web/index.html#fig:matrices-full-board-m5-part1) | [`matrices_full_board_m5_part1.png`](../output/figures/matrices_full_board_m5_part1.png) |
| `matrices_full_board_m5` | [`fig:matrices-full-board-m5-part2`](../output/web/index.html#fig:matrices-full-board-m5-part2) | [`matrices_full_board_m5_part2.png`](../output/figures/matrices_full_board_m5_part2.png) |
| `matrices_hexapawn_m0_black` | [`fig:matrices-hexapawn-m0-black`](../output/web/index.html#fig:matrices-hexapawn-m0-black) | [`matrices_hexapawn_m0_black.png`](../output/figures/matrices_hexapawn_m0_black.png) |
| `matrices_hexapawn_m0_white` | [`fig:matrices-hexapawn-m0-white`](../output/web/index.html#fig:matrices-hexapawn-m0-white) | [`matrices_hexapawn_m0_white.png`](../output/figures/matrices_hexapawn_m0_white.png) |
| `matrices_hierarchical_m8` | [`fig:matrices-hierarchical-m8`](../output/web/index.html#fig:matrices-hierarchical-m8) | [`matrices_hierarchical_m8.png`](../output/figures/matrices_hierarchical_m8.png) |
| `matrices_kriegspiel_krk_m9` | [`fig:matrices-kriegspiel-krk-m9-part1`](../output/web/index.html#fig:matrices-kriegspiel-krk-m9-part1) | [`matrices_kriegspiel_krk_m9_part1.png`](../output/figures/matrices_kriegspiel_krk_m9_part1.png) |
| `matrices_kriegspiel_krk_m9` | [`fig:matrices-kriegspiel-krk-m9-part2`](../output/web/index.html#fig:matrices-kriegspiel-krk-m9-part2) | [`matrices_kriegspiel_krk_m9_part2.png`](../output/figures/matrices_kriegspiel_krk_m9_part2.png) |
| `matrices_kriegspiel_krk_m9` | [`fig:matrices-kriegspiel-krk-m9-part3`](../output/web/index.html#fig:matrices-kriegspiel-krk-m9-part3) | [`matrices_kriegspiel_krk_m9_part3.png`](../output/figures/matrices_kriegspiel_krk_m9_part3.png) |
| `matrices_learning_m12` | [`fig:matrices-learning-m12`](../output/web/index.html#fig:matrices-learning-m12) | [`matrices_learning_m12.png`](../output/figures/matrices_learning_m12.png) |
| `matrices_minichess_gardner_m1` | [`fig:matrices-minichess-gardner-m1`](../output/web/index.html#fig:matrices-minichess-gardner-m1) | [`matrices_minichess_gardner_m1.png`](../output/figures/matrices_minichess_gardner_m1.png) |
| `matrices_multiagent_m11` | [`fig:matrices-multiagent-m11-part1`](../output/web/index.html#fig:matrices-multiagent-m11-part1) | [`matrices_multiagent_m11_part1.png`](../output/figures/matrices_multiagent_m11_part1.png) |
| `matrices_multiagent_m11` | [`fig:matrices-multiagent-m11-part2`](../output/web/index.html#fig:matrices-multiagent-m11-part2) | [`matrices_multiagent_m11_part2.png`](../output/figures/matrices_multiagent_m11_part2.png) |
| `matrices_perception_m10` | [`fig:matrices-perception-m10-part1`](../output/web/index.html#fig:matrices-perception-m10-part1) | [`matrices_perception_m10_part1.png`](../output/figures/matrices_perception_m10_part1.png) |
| `matrices_perception_m10` | [`fig:matrices-perception-m10-part2`](../output/web/index.html#fig:matrices-perception-m10-part2) | [`matrices_perception_m10_part2.png`](../output/figures/matrices_perception_m10_part2.png) |
| `matrices_strategic_regime` | [`fig:matrices-strategic-regime`](../output/web/index.html#fig:matrices-strategic-regime) | [`matrices_strategic_regime.png`](../output/figures/matrices_strategic_regime.png) |
| `opponent_posteriors` | [`fig:posteriors`](../output/web/index.html#fig:posteriors) | [`opponent_posteriors.png`](../output/figures/opponent_posteriors.png) |
| `perception_e9` | [`fig:perception`](../output/web/index.html#fig:perception) | [`perception_e9.png`](../output/figures/perception_e9.png) |
| `probing_archived_scores` | [`fig:probing-archived-scores`](../output/web/index.html#fig:probing-archived-scores) | [`probing_archived_scores.png`](../output/figures/probing_archived_scores.png) |
| `probing_cost` | [`fig:probing-cost`](../output/web/index.html#fig:probing-cost) | [`probing_cost.png`](../output/figures/probing_cost.png) |
| `probing_distinguishability` | [`fig:probing-distinguishability`](../output/web/index.html#fig:probing-distinguishability) | [`probing_distinguishability.png`](../output/figures/probing_distinguishability.png) |
| `scaling_forms` | [`fig:scaling-forms`](../output/web/index.html#fig:scaling-forms) | [`scaling_forms.png`](../output/figures/scaling_forms.png) |
| `scaling_selection` | [`fig:scaling-selection`](../output/web/index.html#fig:scaling-selection) | [`scaling_selection.png`](../output/figures/scaling_selection.png) |
| `score_matrix` | [`fig:score-matrix`](../output/web/index.html#fig:score-matrix) | [`score_matrix.png`](../output/figures/score_matrix.png) |
