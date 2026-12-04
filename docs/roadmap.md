# Roadmap and status

Status words: **built** (implemented, tested, GNN-conformant), **partial**, **not started**.
Measured results for every built family are in [results.md](results.md).

## Model families (SPEC §5)

| Family | Status | GNN document(s) | Evidence |
|---|---|---|---|
| M0 Hexapawn | built | `hexapawn_m0_{white,black}` (T-A) | E1; minimax-limit tests |
| M1 Gardner minichess | built | `minichess_gardner_m1` (T-C) | E1m; 8×8 differential; self-computed perft |
| M2 KPK, M3 KRK, M4 KQK | built | `endgame_{kpk_m2,krk_m3,kqk_m4}` (T-B + T-C) | TB, E2, E3; golden maxima |
| M5 full board | built | `full_board_m5` (T-C) | V, B, A1 |
| M6 opponent modeling | built | `full_board_m5` | E5, E6, E17 |
| M7 evaluation uncertainty | built | `eval_uncertainty_m7` (T-A, calibrated) | E4 |
| M8 hierarchy | built | `hierarchical_m8` (T-A, authored) | E7 |
| M9 Kriegspiel (KR vs K) | built | `kriegspiel_krk_m9` (T-C, exact belief) | E8 |
| M10 perception | built | `perception_m10` (T-C, synthetic camera) | E9 |
| M11 multi-agent / theory of mind | built (depth 1) | `multiagent_m11` (T-C) | E11 |
| M12 learning | built | `learning_m12` (T-A) | E10; `gnn-chess learn` |

## Phases (SPEC §26)

| Phase | Status |
|---|---|
| P0 oracle, perft, round trips, skeleton, CI | Built. The hosted workflow is manually dispatched and [local gates](testing.md) provide exact-commit evidence |
| P1 M0, exemplar, generators, GNN validation | built; GNN's own render/execute backends are not used (agents bind the parsed documents and run in NumPy) |
| P2 KPK/KRK | built (plus KQK) |
| P3 M5 planner, engine bridge | built for the model-only track; the UCI runner and shim exist, no external engine is calibrated |
| P4 M6/M7, learning, calibration | built |
| P5 hierarchy, visualization, annotated PGN, GUI | built (loopback dashboard, figure registry, game, tournament and model explorers) |
| P6 Kriegspiel, embodied | Kriegspiel KR vs K built; embodiment limited to the synthetic perception model |
| P7 multi-agent, learning loops, manuscript | depth-1 theory of mind, offline learning and the manuscript pipeline built |

## Open work

- Joint changes across multiple non-depth model dimensions. E14 sweeps one
  dimension at a time, and [E16](interactions.md) measures selected interactions
  of depth with epistemic weight, evaluation preference, and future-choice
  precision.
- External anchoring of the internal Elo scale, for example against a UCI
  engine at fixed strength levels run offline, so pool ratings can be placed
  on a public scale.
- Deeper search with pruning or transposition caching, to extend the compute
  axis of E13 and E14 beyond horizon 4.
- Configurations between h1 and h2 in cost (for example, a planner option that
  narrows the first reply node), so the shape of the rise that E15's laws
  disagree about is observed rather than inferred from its ends.
- Full Kriegspiel beyond KR vs K (particle beliefs, tier T-D).
- Measured camera confusion matrices and a physical-board bridge.
- Learning from real game corpora (adapters with per-dataset licence records).
- Chess960 castling, further variants, deeper theory of mind.
- Upstream proposals to GNN: TensorRef sidecars, a TransitionOracle section,
  dynamic-size modalities.
