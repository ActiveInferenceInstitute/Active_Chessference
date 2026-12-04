# src/gnn_chess/complexity — agent guidance

Complexity accounting behind experiment C1 (`docs/complexity.md`).

- `accounting.py` reads parsed GNN documents. Joint sizes are kept as log10
  values; symbolic dimensions are resolved only by the bounds documented in its
  docstring. `gnn_estimates` calls the pinned GNN's
  `gnn.type_checker.estimation`, which is outside GNN's declared consumer
  surfaces: verify the parser pin first, record failures, never let it crash C1,
  and label its outputs as upstream heuristics.
- `chess_stats.py` may use python-chess only behind `importlib.util.find_spec`,
  inside functions (it is a GPL test-only dependency, never a runtime import).
- `planner_cost.py` counts planner feature evaluations by temporarily wrapping
  the planner module's imported `features` name; it must stay
  behaviour-preserving and restore the name in `finally`.
- Prefer deterministic counts to wall-clock time; other jobs may share the CPUs.
