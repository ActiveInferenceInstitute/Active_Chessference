# InstituteOS integration — Active_Chessference

## Identity

| Field | Value |
| --- | --- |
| Repository | `ActiveInferenceInstitute/Active_Chessference` |
| Affiliation | `institute` |
| Category | `research-software` |
| Status | `active` |
| Maturity | `released` |
| Steward | Active Inference Institute |
| Default branch | `main` |
| Current release | paper-v1 |
| License | `MIT` |
| Citation | Friedman, D. A. Chess as Generative Models (Active_Chessference, preprint v1). |

## Federation

| Setting | Value |
| --- | --- |
| Dashboard mode | `repos` |
| Analytics | `true` |
| Dashboard | `true` |
| Sync policy | `pull` |
| Registries | — |
| Tags | chess, gnn, active-inference, expected-free-energy, opponent-modeling, python |

## Ecosystem relations

| Repository | Relation | Note |
| --- | --- | --- |
| `ActiveInferenceInstitute/InstituteOS` | `referenced-by` | Federated via the InstituteOS .aii manifest. |
| `ActiveInferenceInstitute/Generalized_Notation_Notation` | `depends-on` | Pinned GNN v6.0.0 consumer; see .github/gnn-pin.json and .github/GNN.md. |

## Key artifacts

| Path | Kind | Description |
| --- | --- | --- |
| `README.md` | `doc` | Repository overview. |
| `SPEC.md` | `doc` | GNN_Chess specification. |
| `LICENSE` | `doc` | License. |
| `AGENTS.md` | `doc` | Agent guidance. |
| `CITATION.cff` | `citation` | Citation metadata. |
| `pyproject.toml` | `code` | Python package configuration (distribution gnn-chess). |
| `src/gnn_chess` | `code` | Core package (GNN chess models, rules oracle, agents, engines). |
| `tests` | `test` | Test suite. |
| `docs` | `doc` | Documentation tree. |
| `manuscript` | `publication` | Manuscript sources for Chess as Generative Models. |
| `release-manifest.tsv` | `publication` | Release manifest for the combined manuscript PDF and tournament explorer (large-outputs-v2); scripts/fetch_release_assets.sh restores them. |

## Portable tasks

| Task | Command | Working directory | Description |
| --- | --- | --- | --- |
| `test` | `./run.sh test` | `.` | Run the fast test suite. |
| `docs` | `./run.sh docs` | `.` | Check documentation links, index and model explorer drift. |
| `gnn` | `./run.sh gnn` | `.` | Check the GNN importer pin, model drift and conformance. |

## Validation

```bash
python -m aii_platform.aii_sidecar.validate <repo> --completeness
python -m aii_platform.aii_sidecar docs <repo> --overwrite
python -m aii_platform.aii_sidecar.run <repo> --list
```

The sidecar is valid when `validate` prints `OK` and reports no missing artifact,
manifest, link, or declared-doc path. Completeness is a curation target, not a
runtime requirement.

## Data boundary

This sidecar carries metadata only. It does not grant execution permission, does not
replace the repository's own documentation, and must not be used to move private
content into a public repository. Task execution is limited to trusted checkouts.
