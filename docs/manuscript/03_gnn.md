# From GNN declarations to executable chess models {#sec:gnn}

## GNN documents, parser pin, and conformance checks {#documents-pin-and-conformance}

Every model is a GNN Markdown document with the standard sections
(`StateSpaceBlock`, `Connections`, `InitialParameterization`, `Equations`,
`Time`, `ActInfOntologyAnnotation`, `ModelParameters`) and one extension
section, `ChessBinding`, made of `chess:key=value` lines. The pinned parser
(GNN v6.0.0, commit `574a43ed`) passes the extension section through
unchanged. Every symbolic dimension is declared with its concrete
type-checking bound, so the pinned type checker reports no findings. The
repository consumes GNN in the way the GNN downstream-adoption guide
prescribes. A pin file names the release, the commit, the specification
files and the SHA-256 of seven parser files. A pointer file names the pin, the
revision and the conformance job. The upstream importer reader
(`python -m gnn.importers check --require-pointer`) validates all three. At run
time an agent refuses to load a model unless the installed parser's version
and file digests match the pin and the model's bytes match the package
manifest.

Conformance connects syntax, provenance, and selected executable
properties. The parser first produces the model representation used by
the binder. Digests then identify the parser files, declaration, sidecars,
and oracle implementation under review. Executable family checks test
the stated properties of that bound artifact. Generated
documents must be byte-identical to their generator's current output. Each
model family registers a check that binds the parsed document and compares
it, field by field, with the implementation. Inline tensors are compared with
tensors re-derived from the rules. Declared factor cardinalities are compared
with the encoder, declared features with the feature functions, and the
recorded oracle digest with the installed rules sources. The packaged
inventory is {{MODEL_COUNT}} models, all of which conform (@tbl:inventory).

## Representation tiers for tensors and transitions {#representation-tiers}

The specification distinguishes four ways a tensor can exist:

- **T-A, inline.** Every number is in the document (Hexapawn; the strategic
  exemplar).
- **T-B, sidecar.** Arrays live in a hashed file beside the document, and the
  document records the file's digest (the endgame tablebases).
- **T-C, oracle.** A declared, digest-pinned function computes a transition or
  likelihood on demand (the full-board transition `B_board`, the opponent-reply
  likelihood over the legal list).
- **T-D, approximate belief.** A belief is represented by factored marginals or
  particles. The Kriegspiel model needs none of this, because its hidden factor
  is small enough to keep an exact belief.

A backend declares the representation tiers it can evaluate. An unsupported
tier is an explicit conformance failure. A bounded planner may still restrict
which legal moves it searches at runtime, according to its declared
beam rule.

The tiers separate the specification from any one inference engine, and
engines need different things. A dense-tensor library such as pymdp
[@heins2022pymdp] works from tensors held in memory, which only tier T-A
supplies as written. A message-passing engine works from the model's
factorisation and local constraints [@bagaev2023reactive], which the
`Connections` section declares. Every engine needs the oracle for tier T-C.
Declaring the tier turns these requirements from conventions into
something a backend can check.

## The full-board declaration and its factors {#the-full-board-declaration}

The full-board document declares {{FULL_BOARD_HIDDEN_FACTORS}} hidden factors:

- 64 squares with 13 values each (empty, then white and black pawn, knight,
  bishop, rook, queen, king);
- side to move, a 16-value castling-rights bitmask, a 9-value en passant file,
  and an 11-bin halfmove clock;
- the opponent's type;
- the game's eventual outcome from the agent's side.

All 64 squares are observed through one tied likelihood `A_sq`. Declared as
the identity it makes the board fully observed; replaced by a confusion matrix
it becomes the perceptual model (@sec:hidden). Controls index the dynamic
legal-move list in sorted-UCI order. The symbolic dimension `num_legal_moves`
is declared at its type-checking bound of 218, the largest legal-move count
known for standard chess, and the controls parse it as a named reference.
That is how the declaration expresses the specification's open question about
dynamic action sets. Tree-search formulations of active inference face the same question and answer it procedurally, by expanding only the actions that exist at each node [@champion2022branching]. GNN has no declarative counterpart yet. The document has
{{FULL_BOARD_EDGES}} connections, written out explicitly: tied observations,
the oracle handle's inputs and outputs, the opponent-reply likelihood's
dependence on the board and type, and the outcome's dependence on the board.

| Model | Family | Tier | Hidden factors | Edges |
|---|---|---|---:|---:|
| Hexapawn (black) | M0 | T-A | {{INV_HEX_B_FACTORS}} | {{INV_HEX_B_EDGES}} |
| KPK endgame | M2 | T-B + T-C | {{INV_KPK_FACTORS}} | {{INV_KPK_EDGES}} |
| Full board | M5 + M6 | T-C | {{FULL_BOARD_HIDDEN_FACTORS}} | {{FULL_BOARD_EDGES}} |
| Kriegspiel KR vs K | M9 | T-C | {{INV_KRIEG_FACTORS}} | {{INV_KRIEG_EDGES}} |
| Perception | M10 | T-C | {{INV_PERC_FACTORS}} | {{INV_PERC_EDGES}} |

: Selected packaged models. All {{MODEL_COUNT}} packaged models parse under the
pinned GNN parser and pass their family conformance checks; the full inventory
is in Supplement S1 (@sec:supp-models). {#tbl:inventory}

The full-board document, drawn from its parsed declarations, is in
@fig:factor-graph. The graph shows which tensors exist; Supplement S3
(@sec:supp-matrices) inventories their representations using drawn values,
sidecar summaries, and listings for arrays whose values are supplied by an
oracle or position-dependent rule. For the
full board, the identity likelihoods (@fig:matrices-full-board-m5-part1) are
what make the board fully observed, and the opponent-type precisions, weights
and outcome preferences follow in @fig:matrices-full-board-m5-part2. The
perceptual model differs only in its square likelihood, a confusion matrix
whose off-diagonal mass is the noise (@fig:matrices-perception-m10-part1).

![The full-board GNN document as a factor graph, drawn from the parsed declarations rather than by hand. Columns run from parameters and priors through likelihoods and transitions to hidden factors, observations and the policy. The sixty-four tied square factors are grouped into one node; the rules-oracle handle stands in for a dense transition tensor; the opponent-type factor feeds the reply likelihood, and the outcome factor carries the preferences that score plans.](../../output/figures/factor_graph.png){#fig:factor-graph}
