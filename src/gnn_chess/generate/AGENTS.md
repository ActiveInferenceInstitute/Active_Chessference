# src/gnn_chess/generate — agent guidance

Deterministic model generators (SPEC §15).

- `MODELS` is the registry; `generate(check=True)` is the drift guard.
- Generators must be deterministic and record provenance in Footer/Signature.
- After changing a generator, run `gnn-chess generate` and commit the
  documents and `models/manifest.json` together.
- `minichess.py` (M1) and `learning.py` (M12) emit the minichess and learning
  documents; the M1 document records the minichess engine's source digest.
