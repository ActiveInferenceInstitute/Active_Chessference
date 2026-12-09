# Read the manuscript

Start with the [combined PDF](https://github.com/ActiveInferenceInstitute/Active_Chessference/releases/download/paper-v1/active_chessference_paper_v1.pdf)
or the [HTML reader](../output/web/index.html). The cover follows one worked
position. The two graphical abstracts introduce the GNN model family and the
agent's move selection, search and opponent inference. Cite Preprint v1 by its
[version DOI](https://doi.org/10.5281/zenodo.24837996). For measured results,
start at [the evidence map](../manuscript/13_results.md).

## Read offline

Download the archive from the [paper-v1 release](https://github.com/ActiveInferenceInstitute/Active_Chessference/releases/tag/paper-v1)
and keep the [output tree](../output/) together. The HTML reader and
standalone chapters use relative links to figure files, equation assets and
fonts. The combined reader supplies the numbered sections and bibliography.
Chapter pages link back to that edition for cross-references outside their own
section.
The [model explorer](../output/web/model_explorer.html) is also an offline
artifact. The [dashboard](dashboard.md) is a separate loopback application.

## Find the authored source

[The manuscript directory](../manuscript/) contains the Markdown, bibliography,
render configuration and evidence inventories. [The module registry](../manuscript/modules.json)
records the experiment receipts, figures, tables and model families carried
by each section.

| Module | Responsibility |
|---|---|
| [`00` front matter](../manuscript/00_abstract.md) | Abstract, [model-family graphical abstract](../manuscript/00_ga1_models.md), and [agent graphical abstract](../manuscript/00_ga2_agent.md) |
| [`01`–`04` foundations](../manuscript/01_introduction.md) | Research question, decision models, GNN declarations, and the rules oracle |
| [`05`–`09` model families](../manuscript/05_exact.md) | Exact games, the full-board agent, hidden conditions, planning variants, and learning |
| [`10`–`12` analyses](../manuscript/10_complexity.md) | Computational cost, internal ratings, sensitivity, and interactions |
| [`13` evidence map](../manuscript/13_results.md) | Experiments and the sections that support their claims |
| [`14`–`16` interpretation](../manuscript/14_discussion.md) | Limits, reproducibility, and conclusions |
| [`20`–`23` supplements](../manuscript/20_supplement_models.md) | Generated model catalogue, provenance and tensor plates, plus the authored [formalism](../manuscript/23_supplement_formalism.md) |
| [`99` references](../manuscript/99_references.md) | References drawn from [the bibliography](../manuscript/references.bib) |

## Trace a claim or a figure

- Start with the [experiment receipt](../output/results.json) for the recorded
  command, source commit, environment and result. The [generated result guide](results.md)
  and [provenance supplement](../manuscript/21_supplement_provenance.md) make those
  entries easier to navigate.
- The [archived analysis receipt](../output/archived_analysis.json) records
  supplementary E16 and E17 calculations from retained rating draws and game
  records. The [worked cover receipt](../output/figures/cover_receipt.json)
  records its one seeded position and conditional forecast.
- The [figure inventory](figures.md) links the builders and evidence sources.
  The [manuscript registry](../manuscript/figures.json) maps paper figure IDs to
  files and alternative text.

Use [reproduction](reproduction.md) to check the binding or rebuild the
edition, and [publication](publication.md) to prepare an approved public target.
