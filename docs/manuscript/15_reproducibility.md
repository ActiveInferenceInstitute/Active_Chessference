# Reproducing the figures and tracing their experimental provenance {#sec:reproducibility}

## Commands for rebuilding the evidence and figures {#sec:repro-commands}

The recorded commands cover executable models, games, derived summaries,
and the final figures. The first five entries below distinguish validation,
scientific execution, and re-analysis of the existing archive.

| Artifact | Command |
|---|---|
| Environment | `uv sync --locked` with the recorded Linux Python and uv versions |
| Repository gate | `./run.sh all` (lint, strict types, docs, tests, GNN conformance, manuscript) |
| GNN conformance | `./run.sh gnn` (importer reader, drift guard, cross-boundary validator) |
| Experiments | `uv run --locked --no-sync python scripts/run_experiments.py` |
| Archived comparisons | `uv run --locked --no-sync python scripts/archived_analysis.py` reads the retained games and rating draws |
| Figures | `uv run --locked --no-sync python scripts/make_figures.py` |
| Hydration bindings | `uv run --locked --no-sync python scripts/manuscript/bind_tokens.py` |
| This document | `scripts/manuscript/render.py` against `docxology/template` at the locked commit |
| Model explorer | `uv run --locked --no-sync python scripts/explorer/build_models.py` (`output/web/model_explorer.html`) |
| Game and tournament explorers | `scripts/explorer/build.py`, `scripts/explorer/build_tournament.py` |

Three offline pages accompany the paper. The model explorer shows packaged
factor graphs, variables and connections, along with interactive heatmaps
for available tensor values. It complements the listings and summaries in
Supplement S3 (@sec:supp-matrices). The game explorer
replays seeded games with each move's expected-free-energy decomposition, and
the tournament explorer replays every rated game behind @sec:ratings.

## Provenance of receipts, model pins, and derived results {#sec:repro-provenance}

The experiment receipt `output/results.json` records, for each experiment, the
command, the source commit, the Python and NumPy versions, the platform, the
date and the wall time. The separate `output/archived_analysis.json` records
the input hashes and method for the E16 simultaneous contrasts and the
E17 paired forecast analysis. This path uses archived posterior
observations and aligned rating draws. The cover has its own
`output/figures/cover_receipt.json`, which records one seeded E5 opening and
its conditional forecast. The E5 experiment receipt summarizes opponent-type
identification across its synthetic games. Measurements in the prose use
hydration tokens whose bindings name the source receipt, JSON pointer, and
receipt SHA-256. The render refuses a moved receipt or an unbound token.
The GNN parser is
pinned by release, commit and parser-file digests; the models are pinned by
SHA-256 in a manifest; and the full-board model records the digest of the
rules-oracle sources it was generated against.
