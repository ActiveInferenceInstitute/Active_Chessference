# Verify and reproduce the manuscript

The [reader guide](manuscript/README.md) links the checked-in edition and its source
sections. Use this page to verify a checkout, replay archived calculations,
or rebuild the edition. See the [publication guide](publication.md) for release
preparation.

## Verify a recorded edition

In a source checkout, install the locked environment described in
[the README](../README.md#install-and-run), then run:

```bash
./run.sh manuscript
uv run --locked --no-sync python scripts/manuscript/render.py --require-current
```

The [manuscript gate](testing.md#arms) checks module footprints, cross-references,
figure registry and token bindings. Each [token binding](manuscript/hydration_bindings.json)
identifies a receipt, JSON pointer, and exact SHA-256. [Hydration](../scripts/manuscript/hydrate.py)
refuses missing receipts, changed receipt bytes, and unbound tokens.

[The render binding](../output/reports/render_binding.json) records the source
commit and tree, Template commit, manuscript date, and hashes of the bound
artifacts. The current-binding check accepts a later commit that only changes
`output/` when the recorded source is its ancestor and the bound artifact
bytes still match. Use the [validation report](../output/reports/validation_report.md)
and [artifact manifest](../output/reports/artifact_manifest.json) to inspect
validation and the broader output inventory.

## Rebuild the PDF and HTML

Use the source commit and manuscript date recorded in the render binding
when replaying a prior edition. Use that revision's manuscript configuration
for the Template lock. Current sources use `docs/manuscript/config.yaml`.
The [render driver](../scripts/manuscript/render.py) requires `docxology/template` at the exact locked commit in a clean checkout,
and the project mounted at `projects/working/active_chessference` inside it.
Prepare Pandoc, pandoc-crossref, TeX Live, and the fonts from the locked Template
toolchain instructions. For HTML, install the locked npm dependencies or supply
the verified MathJax packages from that lock. [Renderer lock](manuscript/config.yaml) · [Template browser verification guide](https://github.com/docxology/template/blob/7558ee58c624f7554d45b85dce1c9cc42f754610/docs/guides/native-browser-observers.md)

Run this from the Chessference checkout with an unused mount. Set the two input
values to the recorded source commit and manuscript date for the edition you
are reproducing.

```bash
TEMPLATE=/absolute/path/to/template-at-locked-commit
SOURCE_COMMIT=recorded-source-commit
MANUSCRIPT_DATE=YYYY-MM-DD
MOUNT="$TEMPLATE/projects/working/active_chessference"

(cd "$TEMPLATE" && uv sync --locked --python 3.14 && npm ci --ignore-scripts --no-audit --no-fund)
git worktree add --detach "$MOUNT" "$SOURCE_COMMIT"
cd "$MOUNT"
uv sync --locked --python 3.14
uv run --locked --no-sync python scripts/manuscript/render.py --template-root "$TEMPLATE" --check-only
uv run --locked --no-sync python scripts/manuscript/render.py --template-root "$TEMPLATE" --skip-hydration --manuscript-date "$MANUSCRIPT_DATE"
uv run --locked --no-sync python scripts/z_generate_manuscript_variables.py --check
uv run --locked --no-sync python scripts/manuscript/render.py --template-root "$TEMPLATE" --manuscript-date "$MANUSCRIPT_DATE"
(cd "$TEMPLATE" && uv run --locked --no-sync python scripts/maintenance/refresh_artifact_manifests.py --project working/active_chessference)
uv run --locked --no-sync python scripts/manuscript/render.py --require-current
```

The source pass checks the authored Markdown before injection and needs a mount
with no existing `output/manuscript/` tree. The final pass hydrates the sources
and produces PDF, HTML and validation outputs. The Template maintenance
command snapshots the final output inventory for integrity checks. The render
binding records the source and artifact hashes. Keep the current PDF untracked
and visible to Template's artifact inventory. The driver derives
`SOURCE_DATE_EPOCH` from its source commit unless a recorded override is passed
with `--source-date-epoch`. The displayed paper date is set independently.

## Replay evidence or run experiments

To verify supplementary E16 and E17 analyses against retained rating draws and
game records, run the read-only archive check:

```bash
uv run --locked --no-sync python scripts/archived_analysis.py --check
```

The command without `--check` rewrites [the archived analysis receipt](../output/archived_analysis.json).
[The experiment runner](../scripts/run_experiments.py) executes selected
experiments with `--only` or the complete registered suite by default. New runs
replace the selected entries in `output/results.json` and regenerate
`docs/results.md`. Run new experiments and `--quick` smoke runs in a separate
checkout if you want to preserve the recorded edition. Review any accepted
receipt changes before regenerating the manuscript bindings with
[scripts/manuscript/bind_tokens.py](../scripts/manuscript/bind_tokens.py).

The [figure guide](figures.md) explains which builders read retained evidence,
which replay seeded examples, and how to regenerate the figures and registry.
