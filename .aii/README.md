# .aii — InstituteOS sidecar

This folder is the committed InstituteOS sidecar for **`ActiveInferenceInstitute/Active_Chessference`**.
It records curated institutional metadata that the GitHub
API cannot provide — identity, category, maturity, ecosystem relations, key artifacts,
provenance, and portable tasks — so InstituteOS can federate a unified view across
Institute repositories without touching this project's own content. The schema is
`aii-sidecar/v1`.

## Contents

| File | Purpose |
| --- | --- |
| [`config.yaml`](config.yaml) | Machine-readable metadata; the single source of truth. |
| [`readiness.json`](readiness.json) | Declared tier, baseline commit, and waivers for the AII readiness standard. |
| [`docs/`](docs/README.md) | Sidecar documents: the [`README.md`](docs/README.md) · [`AGENTS.md`](docs/AGENTS.md) folder guides, and [`INTEGRATION.md`](docs/INTEGRATION.md) — how this repository is federated, validated, and operated through InstituteOS. |
| [`README.md`](README.md) · [`AGENTS.md`](AGENTS.md) | Human and agent guidance for this folder. |

## Repository profile

| Field | Value |
| --- | --- |
| Repository | `ActiveInferenceInstitute/Active_Chessference` |
| Category | `research-software` |
| Status | `active` |
| Maturity | `released` |
| License | `MIT` |
| Default branch | `main` |
| Homepage | — |
| Tags | `chess`, `gnn`, `active-inference`, `expected-free-energy`, `opponent-modeling`, `python` |

## Capabilities

- tested
- documentation
- python-package
- publication

## Portable tasks

| Task | Command | Working directory | Description |
| --- | --- | --- | --- |
| `test` | `./run.sh test` | `.` | Run the fast test suite. |
| `docs` | `./run.sh docs` | `.` | Check documentation links, index and model explorer drift. |
| `gnn` | `./run.sh gnn` | `.` | Check the GNN importer pin, model drift and conformance. |

## Links

- **github:** <https://github.com/ActiveInferenceInstitute/Active_Chessference>
- **preprint:** <https://doi.org/10.5281/zenodo.24837996>
- **release:** <https://github.com/ActiveInferenceInstitute/Active_Chessference/releases/tag/paper-v1>

## Validate

The authoritative validator ships in the private `aii-platform` kernel:

```bash
python -m aii_platform.aii_sidecar.validate <repo> --completeness
python -m aii_platform.aii_sidecar docs <repo> --overwrite
python -m aii_platform.aii_sidecar.run <repo> --list
```

If the private environment is unavailable, review `config.yaml` as plain YAML and
check that every declared path exists in the repository.
