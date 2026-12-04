# Testing

## Arms

| Arm | Command | Contents |
|---|---|---|
| `lint` | `./run.sh lint` | `ruff check .` and `ruff format --check .` |
| `types` | `./run.sh types` | `mypy --strict` over `src/gnn_chess` |
| `test` | `./run.sh test` | every test not marked `slow` |
| `test-full` | `./run.sh test-full` | every test |
| `docs` | `./run.sh docs` | relative links resolve; `docs/README.md` lists every doc; `output/web/model_explorer.html` matches a fresh build (`scripts/explorer/build_models.py --check`) |
| `gnn` | `./run.sh gnn` | `python -m gnn.importers check --require-pointer ...`, `gnn-chess generate --check`, `scripts/validate_gnn_spec.py` |
| `manuscript` | `./run.sh manuscript` | `scripts/manuscript/check_modules.py` (module footprints, cross-references, citations, supplements), `bind_tokens.py --check`, `build_figure_registry.py --check`, `hydrate.py --check` |
| `package` | `./run.sh package` | source distribution, wheel built from it, installed model and CLI checks outside the checkout |
| `all` | `./run.sh all` | lint, types, docs, test, gnn, manuscript |

The local Linux gate provides exact-commit review evidence. GitHub Actions
can run lint, types, docs, test and gnn on demand in the single
`gnn conformance (pinned)` job on Python 3.14.10. `test-full` is a local opt-in.

## Linux package check

After `uv sync --locked`, run `./run.sh package` with the pinned `uv` and the
prepared build cache. Its offline build creates a source distribution and a wheel
in temporary storage. The installed wheel reuses the pinned runtime dependencies
from the development environment. The check verifies the console entry point,
model and sidecar data, bundled parser pin, and dashboard assets. It runs from a
temporary directory outside the checkout. The command reports the selected
interpreter and exercises the package against already installed dependencies. A fresh
install and interpreter-range evidence belong with the [publication checks](publication.md#qualify-the-exact-candidate).
The source gates and manuscript validation use the full repository, including
its tracked evidence inputs.

## Layers (SPEC §23)

| Layer | Where | What it proves |
|---|---|---|
| Unit | `test_oracle.py`, `test_efe.py`, `test_encoding.py` | rules edge cases (castling, en passant pins, promotion, disambiguation, terminations); EFE identities |
| Property | `test_efe.py` (Hypothesis), `test_encoding.py` | `risk = cost − entropy`; encode/decode round trip; colour-flip antisymmetry of every feature; flip preserves perft |
| Differential | `test_differential.py` | legal move sets, FEN, SAN, outcomes, repetition and PGN agree with python-chess over random games; perft depth 2 agrees on six positions |
| Perft | `test_oracle.py` | reference counts on six positions (depth 4 for two of them in the slow profile) |
| Contract | `test_gnn_models.py` | pinned parser verified; pin lists every model; drift guard; tampered digest rejected; M0 tensors equal the oracle derivation; full-board declaration equals the code; upstream importer reader passes |
| Golden | `test_hexapawn.py`, `test_agent.py` | Hexapawn is a second-player win; minimax limit; mate-in-one and free-material tactics; no stalemating a lone king |
| Integration | `test_agent.py`, `test_interfaces.py` | annotated games stay legal and round-trip through PGN; CLI commands; the UCI shim through the leased runner |
| Families | `test_endgames.py`, `test_kriegspiel.py`, `test_perception.py`, `test_minichess.py`, `test_learning.py`, `test_cognition.py` | fast generators vs the general oracle (endgames, Kriegspiel, 8×8 minichess); tablebase golden maxima; exact belief keeps the true square; perception posterior over legal replies; parameter recovery; plan/situation consistency; M7 calibration re-derivation |
| Interfaces | `test_dashboard.py`, `test_figures.py`, `test_interfaces.py` | dashboard API end to end on an ephemeral loopback port; every registered figure builds; CLI and UCI |
| Slow | marked `slow` | 300-game differential run, perft depth 4, tablebase rebuild byte-identity, baseline wins, opponent-type identification, horizon 3, heavy figures |

## Conformance exit codes

`scripts/validate_gnn_spec.py` exits `0` on pass, `1` on a conformance failure
and `2` when the pinned runtime is unavailable or unverified. Exit `2` is never
a pass.

## Root-container note

The cloud container runs as root. No test here relies on file permissions.
