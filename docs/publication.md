# Prepare a public edition

Start from an identified source revision and a clear deliverable. The paper,
software package, and DOI record have independent metadata and checks.

| Deliverable | Prepare |
|---|---|
| Manuscript or preprint | Freeze the paper source and evidence, verify the PDF and HTML, and preserve the source and render receipts. If a DOI has not been assigned, set `publication.doi_status` to the appropriate status. |
| Software release | Align package, lockfile, README, changelog and citation metadata with the intended version. A `0.2.0` wheel or test receipt belongs to that version. Build and verify the intended release package from its exact source. |
| DOI edition | Set `publication.doi` to the reserved or assigned article DOI, rerender that source, and verify the deposited files against the new binding. A software DOI and an article DOI can refer to different artifacts. |

The version, package and date sources are [project metadata](../pyproject.toml),
[the lockfile](../uv.lock), [citation metadata](../CITATION.cff),
[CodeMeta](../codemeta.json), [the changelog](../CHANGELOG.md), and
[manuscript configuration](../manuscript/config.yaml).

## Qualify the exact candidate

For source and package qualification, use the [local gates](testing.md) with
the locked environment. `./run.sh all` covers the source and documentation,
including manuscript checks. `./run.sh package` exercises the wheel outside
the checkout with previously prepared dependencies. For a software release,
verify installation and supported first-use commands on the Python versions
advertised for that release. Record the source revision, dependency identity,
interpreter and results for the artifacts you will distribute.

For a manuscript or DOI edition, follow the [locked render workflow](reproduction.md#rebuild-the-pdf-and-html)
and run `render.py --require-current`. Open the final PDF and HTML, check that
figures and links work, and keep the HTML tree together for offline distribution.
Include the font notices listed in [Licensing](licensing.md) with any separately
distributed copy of the HTML reader. Retain the [render binding](../output/reports/render_binding.json),
[validation report](../output/reports/validation_report.md) and
[artifact manifest](../output/reports/artifact_manifest.json) with the versioned
edition. Record the exact tag target and artifact SHA-256 values. The tag can
point to an output-only successor of the bound source if the binding remains
current.

## Confirm the public scope

Before creating or publishing a public tag, release, preprint or deposit, or
changing repository visibility, confirm the deliverable, exact source and tag
scope, authorship and consent, licenses, and release date with the owner. Review
the files and, for a visibility change, the repository history and other
surfaces that would become visible. The [licensing guide](licensing.md) records
the project's MIT terms and the separate dependency and asset terms.

A local render or package build verifies a candidate. Publication and any
external service steps follow the approved handoff for that edition.
