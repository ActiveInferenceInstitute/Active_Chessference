# Probing against hard-to-distinguish opponent types (experiment E17)

The full-board agent's expected free energy is the expected cost, minus `ω`
times the information gain about the opponent's type, plus a continuation:

```text
G(u) = E_Q[-ln σ(C_outcome)] + E_Q[-ln σ(C_eval)] − ω · I(opponent type ; reply | u) + E[continuation]
```

`ω` is `epistemic_weight` in `FullBoardParams` (declared 1). The reply
likelihood of type `k` is a softmax, at precision `β_k`, of the type's
weighted features (`W_opp`, `beta_opp` in `full_board_m5.gnn.md`; SPEC §10).
E6 ([cognition.md](cognition.md#e6-the-epistemic-term-and-its-ablation))
found that the information term changes about 3% of the declared agent's
choices and leaves identification speed unchanged against the declared
synthetic types, whose moves are informative whatever the agent plays; E14
([dimensions.md](dimensions.md)) found no reliable Elo effect of `ω`. E17
asks whether probing pays off when the types are harder to tell apart. The
hypothesis under test, not assumed: **probing helps identification more as
the types become harder to distinguish.** The numbers are in
[results.md](results.md) under E17.

## Distinguishability axis

Each type with positive precision has its feature weights shrunk toward the
mean of those types:

```text
W_k(s) = (1 − s) W_k + s · mean_j W_j,   s ∈ {0 (declared), 0.5, 0.8, 0.95}
```

Precisions stay as declared (`β = 3` for `materialist`, `positional` and
`tactician`). The `uniform` type (`β = 0`) is left as declared: its weights
never enter its likelihood. The mean is taken over the three typed hypotheses
rather than all four: including the uniform type's zero row would also scale
the typed weights down by a quarter, which lowers their effective precision
and mixes the separation axis with a precision axis.
`OpponentTypes.shrunk(s)` implements this; `s = 0` returns the declared types
unchanged.

The axis is measured, not only nominal. Over a fixed set of 64 positions
(every third ply of a 24-ply seeded self-play of the declared `tactician`
type from each of the eight suite openings, so both colours are to move), and
every legal agent move from each, E17 records, in nats per opponent reply:

| Measure | What it is |
|---|---|
| JS typed | mean pairwise Jensen–Shannon divergence between the three typed hypotheses' reply distributions |
| JS all | the same over all four hypotheses, including `uniform` |
| I (declared prior) | mutual information between type and reply under the declared prior `D_type` |
| I (typed prior) | the same under a uniform prior over the three typed hypotheses, the relevant quantity once `uniform` is ruled out |
| Headroom | per position, the most informative agent move's I (typed prior) minus the average move's; the most a probe can add over an arbitrary move |

The typed divergence falls about 150-fold from `s = 0` to `s = 0.95` (see
Findings). Against the remaining separation `1 − s` on log axes its local
slope rises from 1.4 to 1.8 across the grid, toward the 2 expected when the
types differ little. The `uniform` hypothesis stays distinct from the others
at every `s`, because it differs in precision, not in weights.

## Matched generative model

At each `s` the agent's declared types and the sampler that generates the
opponent's replies use the same `W(s)`. E17 measures the effects of the
declared epistemic term with this matched likelihood. Both are built from the
bound, manifest-checked full-board document through the player registry
([`../src/gnn_chess/rating/players.py`](../src/gnn_chess/rating/players.py)):

- agents `gnn-h2-shr{s}-epi{ω}` with
  `_declared_variant(2, 4, 4, epistemic_weight=ω, type_shrinkage=s)`;
- opponents `typed-{type}-shr{s}` with `_typed(index, s)`.

Tests check that `s = 0` reproduces the declared agent's parameters and moves
and the declared samplers' moves exactly
([`../tests/test_probing.py`](../tests/test_probing.py)).

## Protocol

- **Agents.** Horizon 2, beams 4/4 (the declared planner), `ω ∈ {0, 1, 4, 16}`
  at every `s`: 16 agents.
- **Opponents.** The three typed hypotheses as true types. The `uniform`
  mover is left out: its reply distribution does not depend on `s`, it is
  told apart from the others by its precision rather than its weights, so it
  does not probe the axis, and the budget went to a second replicate instead.
- **Games.** Every opening of the suite ([ratings.md](ratings.md)) with both
  colours, two replicates: 96 games per `(s, ω)` cell, 32 per true type, 1536
  games in all. E12's ply cap (80 plies after the opening) and adjudication
  (a material lead of 3 pawns) apply.
- **Pairing.** Seeds derive from `(s, true type, opening, colour,
  replicate)` and are shared across `ω`. The agents are deterministic, so the
  four `ω` games of a unit coincide until the agent's choices first differ
  (common random numbers), and every contrast with `ω = 0` is paired.
- **Compute.** Two worker processes (`rating.tournament.run` with a
  per-game play function). Each finished game is appended to a checkpoint, so
  an interrupted run resumes without replaying, and schedule indices do not
  depend on which cells are played, so a run with more replicates resumes an
  earlier one.

## Measures per game

- **Identification.** The truth's posterior after every opponent move (kept
  as its log and the full posterior), whether the posterior mode is on the
  truth, and the stable identification move: the first opponent move from
  which the mode stays on the truth, scored over a fixed window of 20
  opponent moves. A finished game keeps its last posterior to the end of the
  window; `21` means not identified within the window.
- **Changed decisions.** Each decision is compared with the `ω = 0` choice on
  the same evaluations: the lowest expected cost plus continuation, ties
  broken by UCI as the planner does. At horizon 2 no term of `G` depends on
  `ω`, so this is exactly the move the `ω = 0` agent would have played in that
  position. When the choice differs, E17 records the expected cost paid (the
  chosen move's pragmatic value minus the `ω = 0` choice's) and the
  information bought (the difference in expected information gain), in nats.
- **Result.** The agent's score (1, ½, 0), the game length in plies and
  whether the game was adjudicated.

## Analyses

All intervals come from 1000 bootstrap replicates. The resampling unit is a
paired unit, one game per `ω`; units are resampled with replacement within
each `(s, true type)` stratum, with the same draw for every `ω` and measure.

- **Per `(s, ω)`:** mean identification move and the fraction identified; the
  truth's posterior after 5 and 10 opponent moves and its mean log; the
  fraction of decisions changed and the expected cost paid and information
  bought per decision; mean score and game length; the fraction of games
  identical to the paired `ω = 0` game; and the mean posterior curve over the
  window, with bands.
- **Probing benefit at each `s`:** `ω = 1, 4, 16` minus `ω = 0`, signed so that
  positive is better (sooner identification, higher posterior, higher score,
  shorter game), with its interval, `P(benefit > 0)`, `P(benefit < 0)` and a
  plain reading.
- **Trend with `s`:** the least-squares slope of each benefit against `s` over
  the four grid points, with a bootstrap interval. The hypothesis is
  supported if the slope of the `ω = 16` identification benefit is clearly
  positive, contradicted if clearly negative.
- **Translation to score:** across the paired `ω = 16` and `ω = 0` games, how
  often the score and the identification move differ, and their correlation
  when both vary.

## Findings

Measured with `uv run --locked --no-sync python scripts/run_experiments.py
--only E17` (Python 3.14.10, NumPy 2.5.5, Linux x86_64, 2026-12-02): the 1536
games were played at commit `579b322` in 3962 s of wall time on two workers,
while another experiment shared the four cores; the receipt was re-analysed from the
recorded games at `7918149`. Every number is in [results.md](results.md)
(section E17); the receipt is `output/results.json` under `E17`, the games
are in `output/tournament/probing_games.jsonl` and the play log in
`output/tournament/probing_games.runs.json`. Intervals are 95% bootstrap
intervals.

- **The axis works.** The mean Jensen–Shannon divergence between the typed
  hypotheses falls from 0.165 nats per reply at `s = 0` to 0.062, 0.014 and
  0.0011 at `s = 0.5`, 0.8 and 0.95, and the information a reply carries
  about the type (typed prior) from 0.227 to 0.0015 nats. The probing
  headroom falls in absolute terms (0.330 to 0.0068 nats) but grows relative
  to the average move (1.5 to 4.6 times): probing matters relatively more,
  but there is far less to find. Identification slows accordingly: at
  `ω = 0` the truth's posterior after 10 opponent moves is 0.913, 0.774,
  0.550 and 0.333 (a third is chance among three indistinguishable typed
  hypotheses once `uniform` is ruled out).
- **The largest posterior benefit was at the declared types.** At `s = 0`,
  `ω = 16` raises the truth's posterior after 10 opponent moves from 0.913 to
  0.979, a paired benefit of +0.065 [+0.027, +0.106]. Its stable identification
  is 0.66 opponent moves sooner [−0.17, +1.49], an interval that includes
  zero. At `s = 0.5` and 0.8 all intervals for these measures include zero.
  At `s = 0.95`, the posterior benefit is +0.015 [+0.002, +0.029] for
  `ω = 4` and +0.013 [−0.003, +0.031] for `ω = 16`.
- **The posterior benefit shrinks as the types converge.** At `ω = 16`
  the slope of the posterior benefit after 10 moves is −0.067 per unit `s`
  [−0.118, −0.018], contrary to the predicted increase. The slope of the
  stable identification benefit is −0.66 [−2.34, +1.19] and remains unresolved.
- **Why.** The epistemic term is `ω` times an expected information gain, and
  under a matched model that gain is bounded by how different the types
  are. At `ω = 16` the agent changes 17%, 19%, 18% and 9% of its decisions
  across the four `s`, but the information it buys falls from 0.018 to
  0.0078 nats per decision while it pays 0.13, 0.15, 0.09 and 0.05 nats of
  expected cost per decision. When the types barely differ, no move can
  make a reply informative.
- **Every score benefit interval includes zero.** The agent won 99.8% of
  the games. Across the 384 paired `ω = 16` and `ω = 0` games the
  identification move differs in 55.2% and the score in 0.5%. Some arms
  took longer, including 5.0 more plies at `s = 0.8`, `ω = 16` [0.7, 9.8]
  and 3.7 more plies at `s = 0`, `ω = 1` [1.0, 6.3].
- **The declared weight changes more choices than E6 saw, late.** At
  `s = 0`, `ω = 1` changes 10.8% of decisions [6.3%, 14.7%], against E6's
  3%. But 90% of those changes fall from ply 30 on (median ply 54.5),
  against 39% of all decisions, at 0.0097 nats of expected cost per change:
  they break near-ties in won endings, and E6's games stopped at 30 plies.
  At `ω = 16` the changes come early (median ply 12 at `s = 0`).

The intervals across the 12 contrasts per measure are unadjusted. The
interval for `s = 0.95`, `ω = 4` provides exploratory evidence for a small
posterior gain at the highest shrinkage.

## Figures

| Name | Shows |
|---|---|
| `probing_distinguishability` | (a) divergence and information against `s`; (b) the truth's mean posterior against opponent moves for `ω = 0` and `ω = 16` at each `s`; (c), (d) the paired changes from `ω = 0` in the true type's posterior after ten opponent moves and in score per game |
| `probing_cost` | decisions changed, expected cost paid and information bought per decision against `s` for `ω = 1, 4, 16` |

## Limitations

- The types differ only in their feature weights over seven features, and
  the reply likelihood is one-ply Boltzmann. Shrinkage is one way to make
  types hard to distinguish; a lower precision (types blurring into the
  uniform mover) is another, not run here.
- The matched model is a best case for the agent: real opponents are not
  drawn from the agent's hypothesis space.
- The agent plans two plies. It values information only through the next
  reply's information gain and does not plan to exploit what it learns, so
  the value of information here is the declared epistemic term, not a
  decision-theoretic value of information.
- The synthetic opponents are far weaker than the agent, so the score is
  close to its ceiling and leaves little room for identification to pay off.
- Identification is scored over 20 opponent moves with the last posterior
  carried after a game ends, so short games are not penalised and long
  games are truncated.

## Commands

```bash
uv run --locked --no-sync python scripts/run_experiments.py --only E17 --quick   # smoke, about a minute
uv run --locked --no-sync python scripts/run_experiments.py --only E17           # full run
uv run --locked --no-sync python scripts/make_figures.py --only probing_distinguishability,probing_cost
```

An interrupted full run leaves `output/tournament/probing_games.partial.jsonl`;
running the same command again resumes it. With the games file present and no
checkpoint, the command re-analyses the recorded games without replaying them.
