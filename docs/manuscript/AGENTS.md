# Manuscript (`docs/manuscript/`) — editing rules

Start with the [reader and source guide](README.md).

- The body (`00_*`–`16_*`) precedes generated supplements (`20_*`–`22_*`),
  the authored [formalism](23_supplement_formalism.md) and `99_references.md`.
  Renumber sections with `git mv` only while `config.yaml` says
  `release_status: unreleased`. After release, add new numbered files.
- Check the [reader guide](README.md) against the front matter and the
  [root figure links](../../README.md). For links to Markdown sections, copy
  the heading link from GitHub. Keep Pandoc labels such as
  `{#sec:probing-distinguishability}` for manuscript cross-references.
  The documentation gate checks the file path and skips the fragment.
- Every file is a module registered in `modules.json` with its kind and its
  evidence footprint (experiments read, figures and tables defined, model
  families covered). `scripts/manuscript/check_modules.py` re-derives the
  footprint from the prose and fails on any difference. A figure lives in the
  section that discusses it; `13_results.md` is the evidence map, not a figure
  dump. Run `./run.sh manuscript` after any edit here.
- Every number in prose is a `{{TOKEN}}` bound in `hydration_bindings.json` to a
  receipt pointer and digest. Never hand-type a measured value.
- Cite only entries in `references.bib`; each entry records its verification.
- Figures: `../../output/figures/<file>` paths, `{#fig:...}` labels, captions that
  state what is plotted, units and the no-claim boundary; alt text lives in
  the figure registry.
- Claims stay at the strength of their evidence (see `../theory.md`
  "Claims not made").
