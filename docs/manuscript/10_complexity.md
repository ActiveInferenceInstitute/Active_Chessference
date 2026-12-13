# Computational cost across model tiers and planning horizons {#sec:complexity}

A generative model of chess is only useful if inference in it is tractable,
and tractability depends on what the declaration leaves implicit. This section
accounts for cost three ways (experiment C1): exactly, from each parsed
document's declared factors and tensors; with the resource estimator that ships
in the pinned GNN package [@gnn2026repo]; and by measurement with the rules
oracle, replayed in python-chess [@fiekas2026pythonchess] as an independent
check.

## Storage and dense arrays across model tiers {#what-each-representation-tier-avoids}

| Model | Tier | log~10~ states | log~10~ declared entries | Inline values | Sidecar bytes | GNN estimate (KB) |
|---|---|---:|---:|---:|---:|---:|
| Hexapawn (black) | T-A | {{C1_T_HEX_STATES}} | {{C1_T_HEX_DECLARED}} | {{C1_T_HEX_INLINE}} | {{C1_T_HEX_SIDECAR}} | {{C1_T_HEX_GNN_KB}} |
| KQK | T-B + T-C | {{C1_T_KQK_STATES}} | {{C1_T_KQK_DECLARED}} | {{C1_T_KQK_INLINE}} | {{C1_T_KQK_SIDECAR}} | {{C1_T_KQK_GNN_KB}} |
| KRK | T-B + T-C | {{C1_T_KRK_STATES}} | {{C1_T_KRK_DECLARED}} | {{C1_T_KRK_INLINE}} | {{C1_T_KRK_SIDECAR}} | {{C1_T_KRK_GNN_KB}} |
| KPK | T-B + T-C | {{C1_T_KPK_STATES}} | {{C1_T_KPK_DECLARED}} | {{C1_T_KPK_INLINE}} | {{C1_T_KPK_SIDECAR}} | {{C1_T_KPK_GNN_KB}} |
| Kriegspiel KR vs K | T-C | {{C1_T_KRIEG_STATES}} | {{C1_T_KRIEG_DECLARED}} | {{C1_T_KRIEG_INLINE}} | {{C1_T_KRIEG_SIDECAR}} | {{C1_T_KRIEG_GNN_KB}} |
| Gardner minichess | T-C | {{C1_T_MINI_STATES}} | {{C1_T_MINI_DECLARED}} | {{C1_T_MINI_INLINE}} | {{C1_T_MINI_SIDECAR}} | {{C1_T_MINI_GNN_KB}} |
| Full board | T-C | {{C1_T_FB_STATES}} | {{C1_T_FB_DECLARED}} | {{C1_T_FB_INLINE}} | {{C1_T_FB_SIDECAR}} | {{C1_T_FB_GNN_KB}} |

: Exact accounting of selected packaged models from their parsed declarations:
the joint hidden-state size, the dense size of every declared tensor, the
values actually written inline, the bytes of any digest-pinned sidecar, and
the pinned GNN resource estimator's memory figure. Symbolic dimensions are
resolved by the bounds stated in the text. {#tbl:complexity}

The arithmetic behind the representation tiers is in @tbl:complexity. The
full-board document's factors span about 10^{{C1_FB_STATE_LOG10}}^ joint
states, more than the 10^{{C1_RAW_LOG10}}^ of the raw square encoding because
of the castling, en passant, clock, type and outcome factors, and far more than
the roughly 10^{{C1_TROMP_LOG10}}^ legal positions [@tromp2022positions]. A
dense transition over those states, indexed by the legal-move slot, would hold
10^{{C1_FB_DENSE_B_LOG10}}^ entries. The oracle handle replaces it, and the
document writes {{C1_FB_INLINE_VALUES}} values ({{C1_FB_INLINE_BYTES}} bytes)
inline. The symbolic dimension `num_legal_moves` is bounded by the largest
known legal-move count, which both the oracle and python-chess reproduce on
the record position ({{C1_MAX_MOVES}} and {{C1_MAX_MOVES_PC}} moves). Gardner
minichess is smaller but still far from enumerable: 10^{{C1_MINI_STATE_LOG10}}^
states and a dense transition of 10^{{C1_MINI_DENSE_B_LOG10}}^ entries. The
endgame documents are the opposite case. Their declared transition is about
10^{{C1_T_KPK_DECLARED}}^ entries for KPK, but the solved table that the
document pins as a sidecar holds {{C1_T_KPK_SIDECAR}} bytes, because the
transition is sparse and the table stores only distances.

The GNN package's estimator agrees with exact accounting where both describe
the same tensors: for the endgame models its memory figure is the dense size
of the declared tensors at four bytes per element. For oracle-tier models it
reads the bounds the documents declare: `num_legal_moves` at 218 and
`num_board_states` at the joint board size. It therefore reports
{{C1_FB_GNN_KB}} KB for the full board, the dense size of the declared readout
tensor at four bytes per element. That figure is the cost of the declaration,
not of the game it describes; the oracle replaces the tensor the estimator
measures. For all packaged models, @fig:complexity-estimator places the
estimator, the exact dense size and the bytes actually stored side by side.

![What each packaged model costs to hold, on a log scale of bytes: the pinned GNN resource estimator's memory figure (charcoal dots), the exact dense size of every declared tensor (hollow squares) and the bytes the document and its sidecars actually store (black bars). Where the three agree the model is held densely; for oracle-tier models the estimator now reads the declared dimension bounds and lands on the dense size of the declaration, while the document stores only the oracle handle; the endgame sidecars store a solved table far smaller than the dense transition they replace.](../../output/figures/complexity_estimator.png){#fig:complexity-estimator}

## Branching factors and game length in the recorded games {#branching-and-game-length}

Over {{C1_RND_GAMES}} seeded random games ({{C1_RND_POSITIONS}} positions),
the oracle's legal-move counts had mean {{C1_RND_MEAN_B}} and maximum
{{C1_RND_MAX_B}}, and python-chess, replaying the same moves, produced an
identical histogram (@fig:complexity-branching). Random games are long: they
averaged {{C1_RND_MEAN_PLIES}} plies, only {{C1_RND_MATES}} ended in mate, and
{{C1_RND_CAPPED}} reached the cap. Purposeful play is branchier and shorter. In
{{C1_SP_GAMES}} self-play games of the full-board agent ({{C1_SP_POSITIONS}}
positions), the mean branching was {{C1_SP_MEAN_B}} over a mean length of
{{C1_SP_MEAN_PLIES}} plies, giving a Shannon-style tree of
10^{{C1_SP_TREE_LOG10}}^ leaves, below Shannon's 10^{{C1_SHANNON_LOG10}}^
[@shannon1950programming] and Allis's 10^{{C1_ALLIS_LOG10}}^
[@allis1994searching] because the games were shorter than their assumed
lengths. The same arithmetic on random play gives 10^{{C1_RND_TREE_LOG10}}^,
which shows how much such figures depend on the assumed length. The reference
perft counts that experiment V verifies give the exact effective branching
from the initial position: {{C1_PERFT_INIT_D1}}, {{C1_PERFT_INIT_D2}} and
{{C1_PERFT_INIT_D3}} at successive depths. Every magnitude in this section is collected on one axis
in @fig:complexity-ladder.

![Branching and game length (C1). Panel (a) compares the share of sampled positions by number of legal moves in seeded random play and full-board self-play. The independent python-chess replay of the random games coincides with their plotted distribution. In this sample the self-play distribution is shifted toward more legal moves. Panel (b) shows the distribution of random game length in plies under the recorded termination cap.](../../output/figures/complexity_branching.png){#fig:complexity-branching}

![Orders of magnitude on one logarithmic axis: what is enumerated or solved here (Hexapawn, the three endgames, the Kriegspiel joint state), what the full-board and minichess documents declare, the self-play game tree, and the cited estimates of legal positions and game-tree size. Charcoal bars are measured or computed here, grey bars are cited, and hatched hollow bars are dense tensors the representation never builds; the oracle replaces the largest of them.](../../output/figures/complexity_ladder.png){#fig:complexity-ladder}

## Positions evaluated across depths and beam widths {#what-planning-costs}

The full-board planner's measured search effort is the number of feature
evaluations per decision. Counting calls makes repeated evaluations
visible and provides a machine-independent counter for this implementation.
Full-width policy enumeration grows exponentially with the horizon.
Tree-search formulations address this cost through selective expansion
[@champion2022branching; @fountas2020deep]. The counts below show how far
exhaustive expansion and beams take the full-board planner. On
{{C1_PL_POSITIONS}} fixed positions with mean root
branching {{C1_PL_ROOT_B}}, @tbl:planner-cost compares the measured counts with
an analytic model that assumes uniform branching $b$ and agent and reply beams
$B$ and $R$: $b$ at horizon one, $b^2$ at horizon two,
$b\,(b + R(b + B))$ at three and $b\,(b + R(b + Bb))$ at four.

| Horizon | Beams (agent / reply) | Mean | Range | Model at mean $b$ |
|---:|---:|---:|---:|---:|
| {{C1_PL0_H}} | {{C1_PL0_BEAM}} / {{C1_PL0_RBEAM}} | {{C1_PL0_MEAN}} | {{C1_PL0_MIN}}–{{C1_PL0_MAX}} | {{C1_PL0_MODEL}} |
| {{C1_PL1_H}} | {{C1_PL1_BEAM}} / {{C1_PL1_RBEAM}} | {{C1_PL1_MEAN}} | {{C1_PL1_MIN}}–{{C1_PL1_MAX}} | {{C1_PL1_MODEL}} |
| {{C1_PL2_H}} | {{C1_PL2_BEAM}} / {{C1_PL2_RBEAM}} | {{C1_PL2_MEAN}} | {{C1_PL2_MIN}}–{{C1_PL2_MAX}} | {{C1_PL2_MODEL}} |
| {{C1_PL3_H}} | {{C1_PL3_BEAM}} / {{C1_PL3_RBEAM}} | {{C1_PL3_MEAN}} | {{C1_PL3_MIN}}–{{C1_PL3_MAX}} | {{C1_PL3_MODEL}} |
| {{C1_PL4_H}} | {{C1_PL4_BEAM}} / {{C1_PL4_RBEAM}} | {{C1_PL4_MEAN}} | {{C1_PL4_MIN}}–{{C1_PL4_MAX}} | {{C1_PL4_MODEL}} |
| {{C1_PL5_H}} | {{C1_PL5_BEAM}} / {{C1_PL5_RBEAM}} | {{C1_PL5_MEAN}} | {{C1_PL5_MIN}}–{{C1_PL5_MAX}} | {{C1_PL5_MODEL}} |

: Positions evaluated per decision by the full-board planner, by horizon and
beam width, against the analytic model evaluated at the mean root branching.
{#tbl:planner-cost}

The first two plies are exhaustive and cost $b$ and $b^2$. Beyond them the
beams cap the growth, so each further ply multiplies the cost by roughly the
beam width rather than by $b$ (@fig:complexity-planner).

This is the selective regime that Shannon contrasted with full-width
search [@shannon1950programming]. Alpha-beta pruning lowers the cost of
full-width minimax search while preserving its returned value
[@knuth1975alphabeta]. Here a beam changes which continuations contribute
to the expectation, and moves outside the agent beam may still receive
the preliminary static score needed for ranking. The cost of a beam planner
therefore says nothing about its quality on its own; the two have to be
measured together, which is what @sec:dimensions does.

```{=latex}
\clearpage
```

![Positions evaluated per decision against planning horizon (C1), on a log scale, for beams of four (filled circles) and of two (open squares): points are means over the fixed positions and bars their range; the dashed line is the analytic beam model at the mean root branching. The first two plies are exhaustive and cost roughly the branching factor and its square; beyond them each ply multiplies cost by roughly the beam width.](../../output/figures/complexity_planner.png){#fig:complexity-planner}

## Limits of the accounting {#sec:complexity-limits}

These counts are deterministic, but they are not wall-clock costs: they count
feature evaluations and exclude legal-move generation and the free-energy
arithmetic. The estimator's figures are upstream heuristics with fixed
hardware constants and are recorded, not endorsed. Branching depends on the
policy that generates the positions, and neither random play nor four
self-play games resembles human or engine play.
