# Open backlog

Every model family of the SPEC §5 roadmap (M0–M12) is built; their status and
evidence are in [`docs/roadmap.md`](docs/roadmap.md), which is the authority.
This file lists only the work that is still open.

- Joint changes across several non-depth model dimensions (E14 sweeps one
  dimension at a time; E16 covers selected interactions with depth).
- External anchoring of the internal Elo scale, for example against a UCI
  engine at fixed strength levels run offline.
- Deeper search with pruning or transposition caching, to extend the compute
  axis of E13 and E14 beyond horizon 4.
- Planner configurations between h1 and h2 in cost, to observe the shape of
  the rise that E15's laws disagree about.
- Full Kriegspiel beyond KR vs K: particle beliefs, tier T-D.
- Perception (M10): replace the synthetic camera with measured confusion
  matrices and a physical-board bridge.
- Learning (M12) from real PGN corpora, with dataset adapters and per-dataset
  licence records.
- Chess960 castling encoding (rook-file rights, X-FEN and Shredder FEN),
  further variants, deeper theory of mind.
- Upstream proposals to GNN: TensorRef sidecars, a TransitionOracle section and
  dynamic-size modalities (`num_legal_moves`).
- Register this repository in the GNN downstream registry (`importers.json`)
  once the owner approves the listing.
