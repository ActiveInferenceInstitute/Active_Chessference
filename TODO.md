# Open backlog

Ordered by the SPEC §26 roadmap. Status of each model family is in
[`docs/roadmap.md`](docs/roadmap.md).

- M2/M3/M4 endgame models (KPK, KRK, ...): retrograde solver, sidecar tensors
  (tier T-B), tablebase-class agreement tests.
- Evaluation-uncertainty model (M7) with an engine-query control (`u_query`).
- Hierarchical strategic/tactical model (M8) and the flat-vs-hierarchical
  ablation (E7).
- Kriegspiel (M9) with a referee observation model and particle beliefs.
- Perceptual model (M10): replace the identity `A_sq` with measured confusion
  matrices; robustness curve (E9).
- Learning from PGN corpora (M12): opponent temperatures, habit priors and
  calibration reports; dataset adapters with per-dataset licence records.
- Chess960 castling encoding (rook-file rights, X-FEN and Shredder FEN).
- Upstream proposals to GNN: TensorRef sidecars, a TransitionOracle section and
  dynamic-size modalities (`num_legal_moves`).
- Register this repository in the GNN downstream registry (`importers.json`)
  once the owner approves listing a private consumer.
