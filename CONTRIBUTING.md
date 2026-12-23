# Contributing

1. Read [`AGENTS.md`](AGENTS.md) and the `AGENTS.md` nearest to the files you
   change.
2. Install once: `uv sync --locked` (uv 0.13.7 or a later 0.13 release; CI uses 0.13.7; Python 3.12 to 3.14). `./run.sh` declares that release once as `UV_GATE_VERSION` and refuses any other uv before running an arm.
3. Work on a topic branch and open a pull request against `main`. Hosted GitHub Actions is currently unavailable for the Institute's GitHub organization (billing lock), so workflows do not run on push or pull request. Run
   `./run.sh all` on the exact commit; its output is the merge evidence. The
   manually dispatched workflow runs the same arms when Actions is available.
4. GNN models are generated. Change the generator, run
   `uv run --locked --no-sync gnn-chess generate`, and commit the regenerated
   documents and `manifest.json` together. Editing the oracle changes its
   digest, so regenerate after any change under `src/gnn_chess/oracle/`.
5. Numbers in documentation come from executed commands. Regenerate
   [`docs/results.md`](docs/results.md) with `scripts/run_experiments.py`;
   never edit it by hand.
6. Use conventional commit messages.
