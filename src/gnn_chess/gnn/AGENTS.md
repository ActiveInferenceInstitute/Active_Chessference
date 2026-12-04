# src/gnn_chess/gnn — agent guidance

GNN reading, emission and binding (SPEC §6, §15, §21).

- `spec.py` is the only place that imports the upstream parser; it refuses to
  parse unless the installed release and parser digests match
  `.github/gnn-pin.json`.
- `binding.py` builds runtime objects from parsed values (GNN is canonical) and
  holds the cross-boundary checks used by `scripts/validate_gnn_spec.py`.
- `emit.py` writes shortest round-trip decimals so parsed tensors equal the
  generator's bit for bit.
- `minichess_binding.py` binds the M1 (minichess) and M12 (learning) documents
  and registers their family checks with `families.py`.
