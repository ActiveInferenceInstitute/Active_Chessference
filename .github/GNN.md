# GNN conformance

`gnn conformance (pinned)` is the display name of the CI job whose key is
`gnn-conformance` in `.github/workflows/ci.yml`. Its conformance step is the
`gnn` arm of [`../run.sh`](../run.sh) (`./run.sh gnn`); the arms are defined
once, in [`../scripts/gate.py`](../scripts/gate.py), so CI and a local run call
the same code.

The arm reads [`gnn-pin.json`](gnn-pin.json) (`.github/gnn-pin.json`, schema
`gnn-importer-pin/v1`), which pins
`ActiveInferenceInstitute/Generalized_Notation_Notation` at `v6.0.0`
(`574a43ed25670d52e1e6c0a8418ab25cb2f47041`), lists every committed
specification in `spec_files`, and records the SHA-256 of seven upstream
parser files. The installed runtime is the upstream wheel pinned by URL and
SHA-256 in [`../pyproject.toml`](../pyproject.toml); `gnn_chess.gnn.spec`
refuses to parse unless the installed version and parser digests match the pin.

## The reader

Pin and pointer validation have one owner in this estate, `gnn.importers`,
which ships in the pinned revision. The arm runs, in the locked environment:

```bash
python -m gnn.importers check --repo . --require-pointer \
    --workflow .github/workflows/ci.yml --job gnn-conformance --typecheck
```

That call checks the pin's shape and revision, this pointer, and every
specification in `spec_files` with the parser the pin names. `--typecheck`
runs GNN's type checker on each document; the generated documents declare
every dimension token they use (`num_legal_moves`, `num_board_states`,
`num_attempts`, `pi`) with its type-checking bound, so v6.0.0 reports no
findings.

## The drift guard and the validator

`python -m gnn_chess.cli generate --check` fails if a generated model differs
from what its generator emits now. `scripts/validate_gnn_spec.py` then, for
each model in `src/gnn_chess/models/manifest.json`, checks the manifest
SHA-256, runs `validate_gnn_syntax`, parses with the verified upstream parser
and binds the model across the GNN/code boundary:

- Hexapawn (M0): every parsed tensor equals the tensor re-derived from the
  Hexapawn rules oracle, value for value.
- Full board (M5+M6): factor cardinalities equal the square-factor encoder,
  the feature list equals the feature module, the oracle digest equals the
  installed rules sources, the perft counts equal the reference, and every
  inline likelihood and transition is column-stochastic.
- Strategic exemplar: `B` is canonicalised from its declared
  `action_next_state_previous_state` order and checked column-stochastic.

Exit codes: `0` pass, `1` conformance failure, `2` pinned runtime unavailable.
Exit `2` is not a pass; conformance is never inferred from absence.
