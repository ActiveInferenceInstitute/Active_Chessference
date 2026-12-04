# Licensing

This is not legal advice.

| Component | Licence | How it is used |
|---|---|---|
| This repository (code, docs, GNN models it authors) | MIT ([LICENSE](../LICENSE)) | — |
| GNN tooling (`generalized-notation-notation` 5.4.0) | Apache-2.0, per the pinned wheel metadata | Runtime dependency pinned by URL and SHA-256 in [`pyproject.toml`](../pyproject.toml) |
| Upstream GNN specification and prose documentation | CC-BY-4.0 by default, per the pinned [`REUSE.toml`][gnn-reuse] | GNN attribution appears in the [README](../README.md) and [parser pin](../.github/gnn-pin.json) |
| python-chess (`chess` 1.11.2 in the lockfile) | GPL-3.0-or-later, per its [package metadata](https://pypi.org/project/chess/1.11.2/) | `dev` dependency for differential tests and optional research comparisons in `experiments/v_oracle.py` and `complexity/chess_stats.py` |
| NumPy | BSD-3-Clause | runtime dependency |
| MathJax and NewCM JavaScript in the offline reader | Apache-2.0 ([bundled license](../output/web/assets/mathjax-4.0.0/mathjax/LICENSE)) | Typesets equations in the HTML reader |
| New Computer Modern WOFF2 fonts in the offline reader | [GUST Font License](licenses/GUST-FONT-LICENSE.txt), which refers to [LPPL 1.3c](licenses/LPPL-1.3c.txt) or later | The copied fonts carry this notice in their name tables |
| Liberation fonts and LZMA decoder in the offline reader | OFL-1.1 for the fonts, MIT for the decoder | The [bundled font loader](../output/web/assets/source-web-fonts.js) embeds both notices |

The [upstream GNN licensing inventory][gnn-reuse] records file-specific
exceptions, including Apache-2.0 for runnable code alongside the documentation.
See the upstream [`NOTICE`][gnn-notice] for third-party attributions and
[SPEC §24](../SPEC.md#24-licensing-and-legal) for the project policy.

[gnn-reuse]: https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/e2bba8ae2bb5c656558a59cfa5927229f3f4e436/REUSE.toml
[gnn-notice]: https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/e2bba8ae2bb5c656558a59cfa5927229f3f4e436/NOTICE

The NewCM files in `output/web/assets/mathjax-4.0.0/newcm/` come from
[`@mathjax/mathjax-newcm-font` 4.0.0](https://registry.npmjs.org/@mathjax/mathjax-newcm-font/-/mathjax-newcm-font-4.0.0.tgz).
The GUST and LPPL texts are copies of the [GUST notice from TUG](https://tug.org/fonts/licenses/GUST-FONT-LICENSE.txt)
and the [LaTeX Project's LPPL 1.3c](https://www.latex-project.org/lppl/lppl-1-3c.txt).
Carry those notices with any separately distributed copy of the offline reader.

The package includes its own generated KPK, KRK and KQK tablebase sidecars.
Third-party game datasets, opening books, tablebases and engine weights are absent.
Any future dataset adapter must record the dataset's licence, source and hash
(SPEC §13.3).
