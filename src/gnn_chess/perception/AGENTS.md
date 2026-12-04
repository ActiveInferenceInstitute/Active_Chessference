# src/gnn_chess/perception — agent guidance

Perceptual chess (family M10): noisy per-square board readings.

- `camera.py` defines the declared synthetic confusion matrix; the M10
  document's `A_sq` must equal `confusion_matrix(perception_noise)` (checked by
  the family check). It is an assumption standing in for a calibrated
  classifier; replace it with measured confusions before making claims about
  real cameras.
- `inference.py` computes exact posteriors over the oracle's legal replies; do
  not approximate the per-square product without saying so.
- `generate/perception.py` derives the document from the full-board one by
  exact-once substitutions; the family check confirms everything except `A_sq`
  equals `full_board_m5`.
