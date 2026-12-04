# src/gnn_chess/rating — agent guidance

Internal round-robin ratings and compute scaling (experiments E12 and E13).

- `compute.py` measures one decision: positions evaluated (calls of
  `encode.features.features`), legal-move generations inside the planner, and
  wall time. The counters only count; tests check that decisions are
  byte-identical with and without measurement.
- `openings.py` is the fixed eight-line suite. Lines are SAN, parsed by the
  oracle, and must end with White to move.
- `players.py` is the player registry. Every GNN player is bound from a parsed
  document plus declared settings; add a player by adding a `PlayerSpec`, never
  by editing agent code.
- `tournament.py` schedules every opening with both colours, plays games in
  worker processes with deterministic seeds, adjudicates at the ply cap by
  material, and records every game as one JSON line.
- `elo.py` fits Bradley–Terry strengths by minorisation–maximisation (Hunter,
  2004) on the Elo scale, anchored at `random = 0`, with a stratified bootstrap
  over games within pairings.
- `scaling.py` fits weighted least-squares lines of Elo against log compute and
  bootstraps the slope by refitting each bootstrap rating replicate.
- `forms.py` fits the candidate laws of E15 (linear, quadratic, saturating
  power law, logistic in log compute) by variable projection: grid plus
  golden-section search over the nonlinear parameters, exact (generalised)
  least squares for the rest, vectorised over bootstrap replicates. NumPy
  only; fits ending on a search bound are flagged, never silently accepted.
- These are internal ratings of a closed pool, never FIDE or engine-list Elo.
  Report every rating with its interval and game count, and say which games
  were adjudicated.
