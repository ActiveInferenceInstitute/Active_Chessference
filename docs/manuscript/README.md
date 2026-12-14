# Read the manuscript

Start with the [combined PDF](https://github.com/ActiveInferenceInstitute/Active_Chessference/releases/download/paper-v1/active_chessference_paper_v1.pdf)
for the archived edition or the [HTML reader](../../output/web/index.html)
for the working edition. In the current build, a worked position on the cover
leads to four graphical abstracts on pages 2–5. Cite Preprint v1 by its
[version DOI](https://doi.org/10.5281/zenodo.24837996). For measured results,
start at [the evidence map](13_results.md).

| Page | Question | Evidence |
|---|---|---|
| 2 | [How do rules become model documents?](00_ga1_models.md) | Packaged models and the pinned parser |
| 3 | [How does the agent select a move?](00_ga2_agent.md) | Seeded decision and separate planning trace |
| 4 | [When are simulated types distinguishable?](00_ga3_probing.md) | [Probing under Type Convergence (E17)](08_cognition.md#probing-under-type-convergence-e17-secprobing-distinguishability) |
| 5 | [How does playing strength vary with search effort?](00_ga4_strength.md) | [Internal ratings and compute](11_ratings.md) |

In the [probing figure](../../output/figures/ga_probing.png), read the
separation between simulated reply distributions first. Then compare the
posterior mass on the true type across matched games. The [experiment guide](../probing.md)
explains the pairing. A change in identification accuracy alone cannot
establish a change in game score.

## Read offline

Download the archive from the [paper-v1 release](https://github.com/ActiveInferenceInstitute/Active_Chessference/releases/tag/paper-v1)
and keep the [output tree](../../output/) together. The HTML reader and
standalone chapters use relative links to figure files, equation assets and
fonts. The combined reader supplies the numbered sections and bibliography.
Chapter pages link back to that edition for cross-references outside their own
section.
The [model explorer](../../output/web/model_explorer.html) is also an offline
artifact. The [dashboard](../dashboard.md) is a separate loopback application.

## Find the authored source

[The manuscript directory](./) contains the Markdown, bibliography,
render configuration and evidence inventories. [The module registry](modules.json)
records the experiment receipts, figures, tables and model families carried
by each section.

| Module | Responsibility |
|---|---|
| [`00` front matter](00_abstract.md) | Abstract, [model-family graphical abstract](00_ga1_models.md), [agent](00_ga2_agent.md), [probing](00_ga3_probing.md) and [strength](00_ga4_strength.md) graphical abstracts |
| [`01`–`04` foundations](01_introduction.md) | Research question, decision models, GNN declarations, and the rules oracle |
| [`05`–`09` model families](05_exact.md) | Exact games, the full-board agent, hidden conditions, planning variants, and learning |
| [`10`–`12` analyses](10_complexity.md) | Computational cost, internal ratings, sensitivity, and interactions |
| [`13` evidence map](13_results.md) | Experiments and the sections that support their claims |
| [`14`–`16` interpretation](14_discussion.md) | Limits, reproducibility, and conclusions |
| [`20`–`23` supplements](20_supplement_models.md) | Generated model catalogue, provenance and tensor plates, plus the authored [formalism](23_supplement_formalism.md) |
| [`99` references](99_references.md) | References drawn from [the bibliography](references.bib) |

## Trace a claim or a figure

- Start with the [experiment receipt](../../output/results.json) for the recorded
  command, source commit, environment and result. The [generated result guide](../results.md)
  and [provenance supplement](21_supplement_provenance.md) make those
  entries easier to navigate.
- The [archived analysis receipt](../../output/archived_analysis.json) records
  supplementary E16 and E17 calculations from retained rating draws and game
  records. The [worked cover receipt](../../output/figures/cover_receipt.json)
  records its one seeded position and conditional forecast.
- The [figure inventory](../figures.md) links the builders and evidence sources.
  The [manuscript registry](figures.json) maps paper figure IDs to
  files and alternative text.

Use [reproduction](../reproduction.md) to check the binding or rebuild the
edition, and [publication](../publication.md) to prepare an approved public target.
