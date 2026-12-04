# src/gnn_chess/learn — agent guidance

Learning from game records (SPEC family M12, §17).

- `corpus.py` splits multi-game PGN and turns games into move records; it raises
  on an illegal move rather than skipping it.
- `opponent.py` fits each declared type's precision `beta` by maximum likelihood
  of the legal-move softmax (bisection on the concave score) with a game-level
  bootstrap interval, plus a free conditional-logit utility.
- `habit.py` learns opening habits as Dirichlet posteriors per position.
- `calibration.py` reports ECE, Brier score, log loss and reliability bins.
- Settings come from the parsed `learning_m12` document (`bind_learning`); the
  CLI (`gnn-chess learn`) reads any user-supplied PGN offline. No game database
  is shipped or downloaded.
- Report estimates with their intervals and the data they came from; a recovered
  parameter on synthetic data shows the estimator works, not that a real
  opponent follows the model.
