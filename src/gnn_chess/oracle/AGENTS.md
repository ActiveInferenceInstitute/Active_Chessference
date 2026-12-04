# src/gnn_chess/oracle — agent guidance

Rules oracle (SPEC §7). Single source of truth for legality.

- `push` is pure; legal lists are sorted by UCI (GCH-ENC-001).
- Any edit here changes `oracle_hash()`; regenerate the models
  (`gnn-chess generate`) in the same change, or the `gnn` arm fails.
- Behaviour changes need the differential tests against python-chess
  (`tests/test_differential.py`) and perft to stay green; never edit a perft
  constant without an independent cross-check.
- Do not import python-chess here: it is a GPL test-only oracle.
