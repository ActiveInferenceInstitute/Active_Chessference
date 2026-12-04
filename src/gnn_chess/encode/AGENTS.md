# src/gnn_chess/encode — agent guidance

Encoders and features (SPEC §4, §11.3).

- `FACTOR_SIZES` is the contract the full-board GNN declaration is checked
  against; changing it requires regenerating the model.
- Every feature must stay antisymmetric under `flip`
  (`tests/test_encoding.py`). Adding a feature changes `W_eval`/`W_opp` shapes
  in `generate/full_board.py`.
