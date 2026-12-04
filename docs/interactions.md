# Interactions of model dimensions with planning depth (experiment E16)

E14 ([dimensions.md](dimensions.md)) rates the full-board agent while moving
one generative-model dimension at a time around the declared model, which
plans two plies ahead. It cannot say whether a dimension's effect depends on
the others; its first stated limitation is the obvious case, epistemic
weight at greater depth. E16 crosses planning depth with three dimensions and
asks, for each, whether the dimension's effect on internal Elo changes with
depth. The numbers are in [results.md](results.md) under E16, the figures in
[figures.md](figures.md), and the rating protocol is that of
[ratings.md](ratings.md).

## Design

| Factor | Setting | Depths | Settings (declared in bold) | Beams |
|---|---|---|---|---|
| Epistemic weight | `epistemic_weight` ω, the weight of the opponent-type information gain in G | h1, h2, h3 | 0, **1**, 16 | 4/4 |
| Evaluation preference | `lambda_eval` λ, the slope of the evaluation-readout log preference per pawn | h1, h2, h3 | 0, **0.3**, 3 | 4/4 |
| Future-choice precision | `gamma` γ, the precision over the agent's own future choices | h3, h4 | 0, **16** | 2/2 |

Every cell is a registered player in
[`../src/gnn_chess/rating/players.py`](../src/gnn_chess/rating/players.py),
built by `_declared_variant` from the bound, manifest-checked full-board
document with the horizon, beams and one setting changed. Cells already
rated by E12 or E14 are reused:

| Factor | Cells from E12 and E14 | New cells (E16) |
|---|---|---|
| ω | `gnn-h1`, `gnn-h2`, `gnn-h3` (ω = 1); `gnn-noepi` (h2, ω = 0); `gnn-h2-epi16` | `gnn-h1-epi0`, `gnn-h1-epi16`, `gnn-h3-epi0`, `gnn-h3-epi16` |
| λ | `gnn-h1`, `gnn-h2`, `gnn-h3` (λ = 0.3); `gnn-h2-lam0`, `gnn-h2-lam3` | `gnn-h1-lam0`, `gnn-h1-lam3`, `gnn-h3-lam0`, `gnn-h3-lam3` |
| γ | `gnn-h3-b2` (γ = 16), `gnn-h3b2-gam0`, `gnn-h4` (γ = 16) | `gnn-h4-gam0` |

`gnn-noepi` drops the information gain from G rather than weighting it by 0;
a test checks that both give identical G for every move.

Why these depths: γ weighs the agent's own future choices, which the planner
first reaches at horizon 3 (agent, reply, agent). E14 rated γ = 0 at h3 with
beams 2/2; `gnn-h4-gam0` gives the same contrast at h4 and equal beams, so the
γ = 0 penalty can be compared across depth.

## Decision check (degenerate cells)

Some cells cannot differ from the declared player. At horizon 1 the plan ends
after the agent's own move, before any opponent reply, so the information
gain is zero and ω multiplies nothing. Before playing any game, E16 therefore
checks every cell's planner against the declared planner at the same depth:

- **Positions.** Every position in E12's games with `gnn-h1` to move,
  replayed in schedule order with the type belief the declared agent would
  hold there (it observes each opponent move) and the game's history (so
  repetitions count). 600 positions spread evenly over them are checked at
  horizon 1, and 60 of those at deeper horizons.
- **Comparison.** For each non-declared setting: how often the chosen move
  differs, the largest change in G of any move, and whether any pair of moves
  is strictly reversed in G. Differences of at most `TIE_TOLERANCE`
  (1e-9 nats) are floating-point ties. Two moves whose evaluations differ in
  the last bits are ordered by those bits under one setting and by UCI under
  another; that is not a different model.
- **Status.**
  - *inert*: G of every move unchanged;
  - *order-preserving*: G changes, but no pair of moves is strictly reversed,
    so a choice can only differ between moves the model values equally;
  - *decision-preserving*: some pair is reversed, but no choice changes on
    the sample;
  - *active*: some choice changes.
- **Rule.** Inert and order-preserving cells are treated as degenerate under
  the stated tie tolerance. The excluded design cells selected the declared
  move at every checked position in this run. Their ratings and bootstrap
  replicates are inherited from the declared player, so their simple effects
  are zero by construction. Decision-preserving cells are played because
  sample agreement can miss rare changes.

The check also runs γ at horizons 1 and 2, below the design, to confirm the
premise that γ enters the plan only from horizon 3.

Two structural reasons are expected and the check tests them rather than
assuming them:

- **ω at horizon 1** enters G only at opponent nodes, which a one-ply plan
  never reaches, so it should be inert.
- **λ at horizon 1.** G of a move is a strictly decreasing function of its
  leaf evaluation `e` for every λ ≥ 0: the logistic outcome model's expected
  cost falls with `e`, and the evaluation cost `−λ e` (up to a constant) does
  too. A drawn leaf has `e = 0`, where the symmetric outcome model gives
  exactly the draw's cost; a mate has the lowest cost under every λ. So the
  order of moves is the order by evaluation for every λ ≥ 0, and λ at
  horizon 1 should be order-preserving.

The receipt stores the results for every cell under `decision_checks` and
`degenerate_cells`. The tracked `output/tournament/interaction_checks.json`
records the original run in its historical cache format. A new run refreshes
that cache. Later runs reuse checks when the selected positions, planner
configurations, tie tolerance and ordered plan match, including each row's
role in the design.

## Protocol

E14's protocol and functions (`play_after`, `fit_joint` in
[`../src/gnn_chess/experiments/e14_dimensions.py`](../src/gnn_chess/experiments/e14_dimensions.py)):

- every opening of the suite with both colours, the same ply cap and
  material adjudication, seeds derived from the pairing;
- games checkpointed as they finish, so an interrupted run resumes;
- Bradley–Terry ratings refitted jointly on E12, E14 and E16 games
  (`games.jsonl`, `dimension_games.jsonl`, `interaction_games.jsonl`),
  anchored at the random mover, with 1000 bootstrap replicates resampling
  games within each pairing;
- cost per move measured as in E12: positions evaluated (feature-encoder
  calls) and wall seconds.

Each played cell meets its factor's anchors; a pairing already played in E12
or E14 is not replayed, which also completes the anchor sets of the reused
cells:

| Factor | Anchors |
|---|---|
| ω | `typed-tactician`, `typed-materialist`, `typed-positional`, `gnn-h1`, `gnn-h2`, `gnn-h3` |
| λ | `typed-tactician`, `gnn-h1`, `gnn-h2`, `gnn-h3` |
| γ | `gnn-h3`, `gnn-h4` |

The epistemic term concerns the opponent's type, and E14 noted that the GNN
anchors, whose behaviour no declared type matches, make information about
type worth little. The ω cells therefore also meet the materialist and
positional types; `gnn-noepi` and `gnn-h2-epi16` gain the pairings they lacked.

## Analyses

All intervals are 95% bootstrap percentile intervals of the stated contrast,
computed on the joint replicates, and every one carries a plain reading:
"consistent with no effect / interaction / depth gain" when it includes zero.

- **Cells.** Each cell's Elo, interval, games, cost per move and status
  (rated, degenerate, not played).
- **Simple effects.** At each depth, high minus low setting: ω 16 − 0;
  λ 3 − 0 and 0.3 − 0; γ 16 − 0. Each has its interval and `P(> 0)`, the
  share of replicates in which it is positive.
- **Interaction contrasts.** The difference in differences: a simple effect at
  the deeper horizon minus the same effect at the shallower one, for adjacent
  depths and for the extreme depths (h3 vs h1). Zero means the effect does not
  depend on depth.
- **Depth gains.** At each setting, h2 − h1 and h3 − h2 (h4 − h3 for γ).
- **Two-way additive fit** per factor: `Elo = m + a_depth + b_setting + r`.
  It reports the main effects with intervals, the residual interaction `r`
  per cell and each part's share of the between-cell sum of squares.
  - The interaction share is non-negative by construction, and rating noise
    alone gives a positive share. So the fit also reports the share noise
    would give under additivity, `tr(M S) / SS`, where `M` projects onto the
    interaction space and `S` is the bootstrap covariance of the cells.
  - A Wald test of `r = 0` uses the same covariance; `p ≥ 0.05` reads as
    "consistent with no interaction".
- **Cost of γ = 0.** Elo at γ = 16 minus γ = 0 at h3 and at h4 (beams 2/2),
  and the difference between the two.

## Figures

| Name | Shows |
|---|---|
| `interaction_grid` | per factor, the depth × setting table of Elo with intervals; degenerate and unplayed cells marked |
| `interaction_lines` | Elo against depth, one line per setting, one panel per factor |
| `interaction_contrasts` | every difference in differences with its interval and a zero line |

## Limitations

- **A sample, not a proof.** The decision check covers a fixed sample of
  positions. Degeneracy rests on the structural arguments above, and the
  check confirms them on that sample.
- **Ties.** An order-preserving cell can break ties between equally valued
  moves differently from the declared player, so its games could differ in
  those choices. Its expected strength is the declared player's.
- **Statistical power.** Each new cell meets two, four or six anchors (32 to
  96 games), so a difference in differences, which combines four ratings, has
  a wide interval. A contrast consistent with zero is not evidence of
  additivity. The Wald test and the noise share say how much interaction the
  data could have shown.
- **What is crossed.** Depth is crossed with each dimension separately, not
  with all three at once, and at fixed beams (4/4 for ω and λ, 2/2 for γ). The
  h3 cells use beams 4/4 like `gnn-h3`, so they are not comparable with E14's
  h3 2/2 cells.
- **Closed pool.** These are internal ratings anchored at the random mover,
  not FIDE or engine ratings. Ratings of reused cells change slightly because
  the fit now includes E16's games.
- **Cost.** Wall-time costs depend on machine load; positions evaluated do
  not.

## Commands

```bash
# after E12 and E14 (full mode); resumable from output/tournament/interaction_games.partial.jsonl
uv run --locked --no-sync python scripts/run_experiments.py --only E16
uv run --locked --no-sync python scripts/run_experiments.py --only E16 --quick   # smoke, after E12 and E14 --quick
uv run --locked --no-sync python scripts/make_figures.py --only interaction_grid,interaction_lines,interaction_contrasts
```

Games are written to `output/tournament/interaction_games.jsonl`, the joint
bootstrap replicates to `output/tournament/interaction_bootstrap.json` and the
decision check to `output/tournament/interaction_checks.json`.
