# src/gnn_chess/aif — agent guidance

Active inference: EFE primitives, exact planning, opponent types, the
full-board planner and the agents (SPEC §10, §12).

- Agents are bound from parsed GNN documents, never configured only in code.
- Agents return only oracle-legal moves; ties break by sorted UCI.
- Every `G` must stay decomposable into reported components (`EFEComponents`).
- Read `docs/theory.md` before changing the objective: two naive forms were
  measured to fail.
- `generic_planner.py` states the full-board recursion over the `GameRules`
  protocol; with `StandardRules` it must reproduce `planner.Planner` exactly
  (`tests/test_minichess.py`). `minichess_agent.py` uses it with `MinichessRules`.
