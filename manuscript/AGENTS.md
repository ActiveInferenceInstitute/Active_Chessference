# Manuscript (`manuscript/`) — editing rules

Source tree for the Active_Chessference paper. Pipeline:
[`../docs/manuscript.md`](../docs/manuscript.md).

- Body order is filename order (`00_*` … `16_*`, generated supplements
  `20_*`–`22_*`), `99_references.md` last. Sections may be renumbered with
  `git mv` only while `config.yaml` says `release_status: unreleased`; after
  a release, add new numbered files instead.
- Every file is a module registered in `modules.json` with its kind and its
  evidence footprint (experiments read, figures and tables defined, model
  families covered). `scripts/manuscript/check_modules.py` re-derives the
  footprint from the prose and fails on any difference. A figure lives in the
  section that discusses it; `13_results.md` is the evidence map, not a figure
  dump. Run `./run.sh manuscript` after any edit here.
- Every number in prose is a `{{TOKEN}}` bound in `hydration_bindings.json` to a
  receipt pointer and digest. Never hand-type a measured value.
- Cite only entries in `references.bib`; each entry records its verification.
- Figures: `../output/figures/<file>` paths, `{#fig:...}` labels, captions that
  state what is plotted, units and the no-claim boundary; alt text lives in
  the figure registry.
- Claims stay at the strength of their evidence (see `../docs/theory.md`
  "Claims not made").
