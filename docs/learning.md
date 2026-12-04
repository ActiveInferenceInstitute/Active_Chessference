# Learning from games (family M12)

`gnn_chess.learn` estimates the quantities that the full-board model declares
as assumptions, from game records, and reports how well calibrated the
opponent-type posterior is (SPEC §17). No game database is shipped or
downloaded. Corpora are PGN files supplied by the user and read offline.

```bash
uv run --locked --no-sync gnn-chess learn --pgn games.pgn --target opponent --out learned/ --side black
uv run --locked --no-sync gnn-chess learn --pgn games.pgn --target habit --out learned/
```

## What is estimated

**Opponent precisions.** For each declared type `k`, with feature weights
`W_opp[k]` taken from the full-board model, the move likelihood is the
legal-move softmax `P(a) = softmax_a(beta * W_opp[k] . u(a))` (SPEC §10.2), where
`u(a)` are the mover-side features after move `a`.

- **Estimate.** The log likelihood is concave in `beta`, so the
  maximum-likelihood estimate on `beta_bounds` is found by bisection on the
  score.
- **Intervals.** Moves within a game are not independent, so intervals come
  from a game-level (cluster) percentile bootstrap.
- **Type comparison.** Types are compared by penalised maximum likelihood (one
  parameter per type, none for the uniform type).
- **Free utility.** A free linear utility over all features (a conditional
  logit) is also fitted by Newton's method.

**Opening habits.** For every position reached in the first `opening_plies`
plies, the habit over its legal moves has a symmetric Dirichlet prior with
concentration `e_alpha`. The posterior mean is `(e_alpha + n_a) / (K e_alpha + N)`.

**Calibration** (SPEC §17.3). For a set of posterior vectors and the true types,
`calibration()` reports:

- top-label expected calibration error over equal-width bins;
- the multi-class Brier score and log loss;
- the reliability bins (confidence against accuracy).

## The M12 GNN document

`learning_m12.gnn.md` declares the learning settings. The CLI and E10 read them
through `bind_learning`:

- the opponent-type factor and likelihood structure;
- `beta_prior` (the full-board `beta_opp`) and `beta_bounds`;
- `e_alpha`, `opening_plies`, `bootstrap_samples` and `calibration_bins`.

The estimates themselves are data products, not tensors of the file (the
structure-only pattern). The family check (`M12`) requires the declared types,
`W_opp` and starting precisions to equal those of the full-board model it
learns for, and the settings to be in range.

## E10

`gnn_chess.experiments.e10_learning` runs three checks; numbers are in
[results.md](results.md).

1. **Parameter recovery.** White samples moves from one declared type with a
   chosen `beta` against a random mover. `beta` is refitted with its bootstrap
   interval, and the selected type is reported.
2. **Habit recovery.** White's first move is drawn from a fixed random
   distribution and written as PGN, then learned back through the PGN path. The
   total-variation distance to the truth is reported for the Dirichlet
   posterior mean and for the raw frequencies.
3. **Calibration** of the M6 opponent-type posterior after 1, 3, 5, 10 and 15
   observed opponent moves. The agent's own side moves at random, so only the
   inference is tested.

Recovering a parameter on synthetic data shows that the estimator works when
the model is true. It does not show that a real opponent follows the model.
