# Chessference documentation

## Read or reproduce the paper

| Start here | What you can do |
|---|---|
| [Manuscript](manuscript/README.md) | Open the PDF or HTML reader, find a source section, and trace a figure or result to its evidence. |
| [Reproduction](reproduction.md) | Verify a recorded edition, replay archived analyses, or rebuild the paper with the locked renderer. |
| [Publication](publication.md) | Prepare and qualify a preprint, software release, or DOI edition on an approved source revision. |
| [Results](results.md) | Find a measured result and its recorded command, revision, and environment. |
| [Figures](figures.md) | Find a figure builder, its evidence inputs, and the published label and alternative text. |

## Explore the research

| Topic | Guides |
|---|---|
| Model declarations and formulation | [GNN models](models.md), [expected free energy](theory.md), and [prior work](scholarship.md) |
| Games and observations | [Exact endgames](endgames.md), [Gardner minichess](minichess.md), and [hidden information](hidden_information.md) |
| Decision mechanisms | [Metareasoning, hierarchy, and theory of mind](cognition.md), [opponent learning](learning.md), and [probing](probing.md) |
| Compute and strength | [Computational complexity](complexity.md), [internal ratings](ratings.md), and [scaling laws](scaling.md) |
| Model sensitivity | [Dimension sweeps](dimensions.md) and [interactions with planning depth](interactions.md) |

## Use or maintain the software

| Topic | Guides |
|---|---|
| First use | [Installation and CLI examples](../README.md#install-and-run) and the [loopback dashboard](dashboard.md) |
| Implementation | [Architecture](architecture.md), [roadmap and status](roadmap.md), and the [GNN importer pointer](../.github/GNN.md) |
| Verification | [Test and package gates](testing.md) and the [repository operating contract](../AGENTS.md) |
| Distribution and use | [Licensing](licensing.md) and [fair-play policy](fair-play.md) |

The [design specification](../SPEC.md) records the original requirements and
proposals. The [roadmap](roadmap.md) tracks the scope implemented here.

## Which uncertainty remains on a visible board?

Start with the [model comparison](manuscript/00_ga1_models.md) and fix a legal board
position. Distinguish uncertainty over the opponent’s choices from a limit on search
effort. Read the [strength comparison](manuscript/00_ga4_strength.md) with that
distinction in mind and keep the evaluation budget attached to the result.
