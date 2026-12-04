# src/gnn_chess/play — agent guidance

Match runner, baselines and synthetic opponents (SPEC §18).

- `play_game` claims draws automatically and annotates GNN-agent moves.
- Baselines are seeded; results that reach documentation come from
  `scripts/run_experiments.py`.
- `minichess.py`: minichess baselines and `play_mini_game` (M1).
