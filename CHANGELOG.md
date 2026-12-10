# Changelog

All notable changes are recorded here. The format follows Keep a Changelog and
the project uses semantic versioning.

## [Unreleased]

### Added

- Computational complexity accounting (experiment C1, `gnn_chess.complexity`):
  exact state-space, tensor and storage accounting per packaged model beside
  the pinned GNN package's resource estimator; branching and game length
  measured with the rules oracle and replayed in python-chess; perft
  effective branching; the full-board planner's positions evaluated per
  decision against an analytic beam model. Four figures and
  `docs/complexity.md`.
- Manuscript modules with declared evidence footprints (`modules.json` v2):
  each section lists the experiments its tokens read and the figures and
  tables it defines; `scripts/manuscript/check_modules.py` re-derives and
  enforces them, with cross-reference and citation resolution. New gate arm
  `./run.sh manuscript`, included in `./run.sh all`.
- Manuscript section "Computational cost" (C1) and an evidence map that gives
  one row per experiment.
- Internal ratings (E12): 14 players, 816 games over 51 pairings (8 openings,
  both colours), Bradley-Terry ratings on the Elo scale with stratified
  bootstrap intervals and adjudication sensitivity; compute scaling (E13)
  with per-ply marginal gains. `gnn_chess.rating`, `docs/ratings.md`.
- Strength across generative-model dimensions (E14): a horizon x beam grid,
  sophistication (future-choice precision, anticipated belief updates),
  epistemic weight and evaluation-preference slope, rated jointly with E12
  (1552 games); per-dimension sweeps, adjacent steps, best-minus-worst
  sensitivity, a pooled quadratic compute law and the Elo-cost frontier.
  The planner gains `epistemic_weight` and `anticipate_beliefs` (defaults
  leave every decision unchanged). `docs/dimensions.md`, five figures.
- Functional form of strength scaling (E15): linear, quadratic, saturating
  power-law and logistic laws of internal Elo in log compute, fitted by
  variable projection (`gnn_chess.rating.forms`) to E14's joint ratings on
  the depth-and-width set and on every searching GNN configuration; AICc
  under a stated Gaussian noise model with a full-covariance check, Akaike
  weights, leave-one-out errors, bootstrap selection frequencies, parameter
  intervals, marginal Elo per doubling at the depth family's costs, the
  90%-of-asymptote cost with an extrapolation flag, and a wall-time
  robustness check. `docs/scaling.md`, three figures.
- Probing against hard-to-distinguish opponent types (E17): the typed
  hypotheses' feature weights shrunk toward their mean
  (`OpponentTypes.shrunk`, s = 0, 0.5, 0.8, 0.95), with the agent's model
  matched to the sampler at each s; horizon-2 agents with epistemic weight
  0, 1, 4 and 16 play the three typed opponents from every opening with both
  colours, two replicates (1536 games, paired across weights by shared
  seeds). Measures the types' divergence and probing headroom directly, the
  truth's posterior after every opponent move, the decisions the weight
  changed and their expected cost, and the score; bootstrap benefits over
  omega = 0, their trend with s and plain readings. The tournament runner
  takes a per-game play function and resumes runs with more cells.
  `docs/probing.md`, two figures.
- Interactions of model dimensions with planning depth (E16): horizons 1-3
  crossed with epistemic weight (0, 1, 16) and evaluation-preference slope
  (0, 0.3, 3), and horizons 3-4 with future-choice precision (0, 16), rated
  jointly with E12 and E14. A decision check on positions from E12's games
  runs before any game and classifies each setting at each depth as inert,
  order-preserving, decision-preserving or active; degenerate cells are not
  played and take the declared player's rating. Simple effects, differences
  in differences between depths, depth gains, a two-way additive fit with a
  Wald test of additivity, and the cost of gamma = 0 at h3 against h4. Nine
  new registered players, `docs/interactions.md`, three figures. E14's game
  playing and joint fit are now the shared `play_after` and `fit_joint`.
- Manuscript token families: rules in `tokens.json` that bind every member
  of a receipt list or object (986 tokens bound, most generated); the
  manuscript section "Strength and model dimensions".
- Tournament explorer (`output/web/tournament_explorer.html`): ladder,
  strength against compute, score matrix and replay of every rated game.
- Model explorer (`output/web/model_explorer.html`): every packaged GNN
  document with its family, tier, digest and parser, its variables,
  connections and factor graph, and every declared tensor as an interactive
  heatmap (axes named from the document, exact values on hover and by
  keyboard, a slice selector, the house colour scales); offline and
  byte-deterministic, built by `scripts/explorer/build_models.py`, whose
  `--check` runs in `./run.sh docs`.
- The Kriegspiel (M9) heatmaps draw `A_m0`, `A_m1`, `A_m4`, `A_m5`, `B_f0`,
  `B_white` and `D_f0` at one stated position, the start of E8's first game
  (Kb8 Rg1), evaluated by `gnn_chess.kriegspiel.tensors`; the inventory marks
  them "at position". `fig_matrices` exposes the arrays behind its panels
  (`tensor_views`, `endgame_summaries`, `tensor_axes`, `var_labels`).
- README shows the cover and links the three graphical-abstract pages.
- Heatmaps of every tensor each packaged GNN document declares
  (`gnn_chess.viz.fig_matrices`, 19 pages covering 168 tensors), with an
  inventory of how each tensor is drawn; endgame transitions are summarised
  from their tablebase sidecars. Manuscript Supplement S3
  (`22_supplement_matrices.md`) is generated from the inventory.
- A cover figure and three graphical-abstract pages (models, the agent's
  decision, strength and cost) placed after the cover through the Template's
  `paper.frontmatter`.
- Manuscript figures for metareasoning (E4), probing (E6), the plan trace
  (E7), the Hexapawn policy, tablebase mate lengths, precision recovery (E10)
  and the observed score matrix (E12).

### Changed

- Figures live in the manuscript section that discusses them; the results
  section is now an evidence map. Sections 10-13 were renumbered 12-15
  (unreleased) to make room for the analysis modules.
- The hierarchy ablation (E7) is reported in the cognition section; no
  experiment in the receipt is left uncited.
- Every figure follows one house style (`gnn_chess.viz.style`): a
  colour-blind-safe palette with fixed semantic colours, shared type sizes
  and 300 dpi output; captions state what is plotted, units and limits.
- Compact layout: 9 pt type, 0.55 in margins and red hyperlinks.
- Results are regenerated with generalized-notation-notation 6.0.0 (`574a43ed`):
  every packaged document declares its symbolic dimensions, the `gnn` arm
  runs `--typecheck`, and the experiment receipts, figures and manuscript
  tokens were rebuilt. The measured numbers differ from preprint v1; the
  Zenodo version of record remains v1 (DOI 10.5281/zenodo.24837996).

## [0.2.0] - 2026-12-01

### Added

- Every SPEC model family: Gardner minichess (M1), tablebase-verified KPK/KRK/KQK
  endgames with deterministic T-B sidecars (M2-M4), metareasoning with a
  calibrated deep-search control (M7), a plan hierarchy (M8), blind KR vs K
  Kriegspiel with an exact belief (M9), perception with a camera confusion
  matrix (M10), a depth-1 theory-of-mind opponent type (M11), and learning and
  calibration from games (M12). Fourteen packaged GNN documents in total.
- Plug-in registries for experiments, figures and family conformance checks;
  experiments V, M, TB, E1-E11, E1m, A1 and B behind `docs/results.md`.
- Loopback web dashboard (`gnn-chess dashboard`), a self-contained game
  explorer, and registered figures.
- Manuscript locked to `docxology/template` 7558ee58 with receipt-bound tokens,
  a figure registry and a verified bibliography; `docs/scholarship.md`.
- `gnn-chess learn` for offline fitting from user-supplied PGN.

### Changed

- The full-board evaluation readout spans +-40 pawns (161 bins): the A1
  ablation showed the +-10-pawn readout clipping in won endgames.
- Planner horizons now equal ply depth (horizon 3 previously searched four
  plies); the packaged horizon-2 model is unaffected.

## [0.1.0] - 2026-12-01

### Added

- Rules oracle for standard chess (`gnn_chess.oracle`): legal move generation
  in sorted-UCI order, FEN (legal and raw en passant conventions), SAN, UCI,
  PGN with comments, NAGs and variations, perft, and FIDE terminations with
  claimable draws. Perft agrees with the reference counts and with
  python-chess (test-only differential oracle).
- Hexapawn variant oracle and solver; the exact M0 GNN models (one per colour)
  with inline tensors derived from the rules, and an exact
  sophisticated-inference agent.
- The full-board M5+M6 GNN model: 64 square factors with a tied likelihood,
  oracle transitions, opponent-type inference with Boltzmann reply
  likelihoods, outcome and evaluation-readout preferences.
- The SPEC Appendix A strategic exemplar, canonicalised from its declared
  action-major `B` order.
- Pinned GNN v5.4.0 consumer: `.github/gnn-pin.json`, `.github/GNN.md`, the
  `gnn-conformance` CI job (`gnn conformance (pinned)`), a generator drift
  guard and a cross-boundary conformance validator.
- CLI (`gnn-chess`), a leased UCI engine runner and the agent's UCI shim,
  annotated PGN, SVG boards, baseline and synthetic opponents, and the
  experiments script behind `docs/results.md`.
