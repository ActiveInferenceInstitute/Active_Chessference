# src/gnn_chess/viz — agent guidance

Visualisation (SPEC §19). Pure functions returning SVG text; no I/O.

- `figures.py` is the registry: modules named `fig_*` define `FIGURES`, and
  `scripts/make_figures.py` builds them into `output/figures/` with a digest
  manifest. `fig_core.py` holds the core figures (docs/figures.md).
- Builders must be deterministic: fixed seeds and positions, `pyplot()` from
  the registry (Agg backend, house style), PNG saved without a software stamp.
- `fig_matrices.tensor_views` and `endgame_summaries` are the arrays behind
  the matrix panels; `scripts/explorer/build_models.py` draws the same ones in
  `output/web/model_explorer.html`. Rebuild it when they change: `./run.sh
  docs` fails on drift.
- `style.py` is the house style: palette and semantic colour maps, figure
  widths (`FULL_WIDTH` 7 in, `NARROW_WIDTH`), and helpers (`subplots`, `panel`,
  `point_interval`, `grid`, `save`). Take colours from its maps so a group,
  dimension, opponent type or EFE term has one colour in every figure; keep
  `ACCENT` (bright red) for the chosen move. Prefer figure-level legends or direct
  labels over legends on top of data, and let the caption carry the message
  rather than an in-figure title.
