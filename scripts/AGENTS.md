# scripts/ — agent guidance

| Script | Purpose |
|---|---|
| `gate.py` | Defines every gate arm once; `run.sh` and CI call it |
| `validate_gnn_spec.py` | Per-model conformance against the pinned parser; exit 0/1/2 |
| `check_docs.py` | Relative links and the documentation index |
| `check_installed_package.py` | Offline source and wheel build, followed by installed first-use checks |
| `run_experiments.py` | Generates `docs/results.md` and `output/results.json` |
| `explorer/build_models.py` | Writes `output/web/model_explorer.html`; `--check` (docs arm) fails on drift |
| `fetch_release_assets.sh` | Downloads the untracked large outputs listed in `release-manifest.tsv` from the `large-outputs-v2` release and checks each SHA-256 |

Do not add a second definition of a gate command anywhere else.
