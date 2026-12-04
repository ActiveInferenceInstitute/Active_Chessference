# src/gnn_chess/endgames — agent guidance

Exact K+X vs K endgames (M2 KPK, M3 KRK, M4 KQK). See `docs/endgames.md`.

| Module | Role |
|---|---|
| `geometry.py` | Raw index, attack tables, the 8 square symmetries, UCI-ordered move keys |
| `movegen.py` | Vectorised legal moves for every raw index (the endgame "rules oracle") |
| `solve.py` | Retrograde analysis: WDL and DTM in plies; canonical representatives |
| `tablebase.py` | Sidecar encoding, digests, recorded statistics, source hash |
| `build.py` | `python -m gnn_chess.endgames.build [--check]` rebuilds the sidecars |
| `exact.py` | Sparse sophisticated-inference planning and the canonical-frame agent |
| `binding.py` | Bind the GNN documents; the registered M2/M3/M4 family check |
| `play.py` | Play positions out against declared defenders (experiments, tests) |
| `convert.py` | Raw index to and from full-oracle positions |

- `geometry.py`, `movegen.py` and `solve.py` are hashed into
  `chess:rules_oracle_hash`; after editing them run `gnn-chess generate`, and if
  results change, rebuild the sidecars (`python -m gnn_chess.endgames.build`)
  first. The generator never re-solves; a slow test does.
- The generator is checked differentially against `gnn_chess.oracle`
  (`tests/test_endgames.py`); keep that test meaningful when changing rules.
- DTM is in plies everywhere (mate = 0; White-to-move mate in n = 2n − 1).
  The literature golden values (KQK 10, KRK 16 moves) are checked, never edited.
