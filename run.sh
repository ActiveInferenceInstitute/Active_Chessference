#!/usr/bin/env bash
# The repository gate. Every arm is defined once, in scripts/gate.py.
#
#   ./run.sh lint        ruff check + format check
#   ./run.sh types       mypy (strict) over src/gnn_chess
#   ./run.sh test        fast suite (default arm)
#   ./run.sh test-full   every test, including slow
#   ./run.sh docs        relative links, the documentation index, model explorer drift
#   ./run.sh gnn         importer reader, model drift guard, conformance validator
#   ./run.sh manuscript  module footprints, token bindings, figure registry, hydration
#   ./run.sh package     source distribution, wheel, and installed first use
#   ./run.sh all         lint, types, docs, test, gnn, manuscript
#
# Install once with `uv sync --locked`; the gate runs in that environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec uv run --locked --no-sync python scripts/gate.py "$@"
