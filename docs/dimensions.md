# Strength across generative-model dimensions (experiment E14)

E12 rates a pool of agents and E13 fits strength against compute along one
axis, the planning horizon. E14 asks how internal Elo depends on each
dimension of the full-board generative model and its planner, one dimension at
a time, with everything else held at the declared values. The numbers are in
[results.md](results.md) under E14, and the protocol and statistics are those
of [ratings.md](ratings.md).

## Dimensions

| Dimension | Setting | Values (declared in bold) | Players |
|---|---|---|---|
| Depth | `horizon_plies` | 1, **2**, 3, 4 | E12 depth family |
| Width | `beam_width` = `reply_beam` at horizons 3 and 4 | 1, 2, 4, 8 (h3); 1, 2, 4 (h4) | `gnn-h3-b*`, `gnn-h4-b*` |
| Sophistication: future choices | `gamma`, the precision over the agent's own future moves (horizon 3, beams 2/2) | 0, **16**, 64 | `gnn-h3b2-gam*` |
| Sophistication: anticipated learning | `anticipate_beliefs` (horizon 4, beams 2/2) | **updated**, held fixed | `gnn-h4-static` |
| Epistemic weight | `epistemic_weight`, the weight of the opponent-type information gain in G | 0, **1**, 4, 16, 64 | `gnn-noepi` (E12), `gnn-h2-epi*` |
| Pragmatic composition | `lambda_eval`, the slope of the evaluation-readout log preference per pawn | 0, **0.3**, 1, 3 | `gnn-h2-lam*` |

What each dimension means in the model:

- **Depth and width.** The planner expands every legal move at the root and
  every reply at the first opponent node. Deeper levels keep `beam_width` of
  the agent's moves and `reply_beam` of the opponent's replies. E12's depth
  family narrows its beams as it deepens (h3 4/4, h4 2/2), so E14 fills in the
  grid to separate the two.
- **Sophistication.** The planner is sophisticated in the sense of
  Friston et al. (2021). At each of its own future choice points it takes
  `sum_u Q(u) G(u)` with `Q = softmax(-gamma G)`, and it carries the type
  belief that each hypothetical reply would produce down the tree.
  - `gamma = 0` expects to choose uniformly among its beam: it does not plan
    to act on what it will have learned.
  - A large `gamma` expects to choose the best continuation.
  - `anticipate_beliefs = false` keeps the current belief throughout the plan.
    It matters only from horizon 4 on, where a second opponent node follows.
- **Epistemic weight.** `G = expected cost − ω · I(type; reply) + continuation`.
  With MAP move selection, scaling every preference by a constant is
  equivalent to dividing `ω` by it, so this one axis is the epistemic–pragmatic
  balance. In E6, `ω = 1` changed about 3% of choices.
- **Pragmatic composition.** The preference over outcomes (win, draw, loss)
  stays at its declared `C = (−8, 0, 8)`. `lambda_eval` sets how much the
  agent also prefers better evaluations before the game ends. At 0 it
  values only the outcome its bootstrap outcome model predicts. It is
  re-derived exactly as the generator writes it, `C_eval = λ · eval_bins`.

Every variant is the bound, manifest-checked full-board document with one
declared setting changed. The change is recorded in the player registry
([`../src/gnn_chess/rating/players.py`](../src/gnn_chess/rating/players.py)),
and tests check that the declared value reproduces the declared agent.

## Protocol

Each new player meets anchors from E12's pool, chosen near its expected
strength and cost:

| Group | Anchors |
|---|---|
| width grid, sophistication | `gnn-h2`, `gnn-h3`, `gnn-h4` |
| the two costliest cells, `gnn-h4-b4` and `gnn-h3-b8` (several seconds per move) | `gnn-h3`, `gnn-h4` |
| epistemic weight, pragmatic composition | `typed-tactician`, `gnn-h1`, `gnn-h2`, `gnn-h3` |

The protocol is E12's: every opening with both colours, the same ply cap and
adjudication, and seeds derived from the pairing. Ratings are refitted on
E12's and E14's games together, anchored at the random mover, so every point
sits on E12's scale. Intervals come from 1000 bootstrap replicates that
resample games within each pairing.

## Analyses

- **Per dimension:** each point's Elo and interval; its difference from the
  declared reference with an interval and `P(better)`; the steps between
  adjacent values, with Elo per doubling of cost where cost changes; the best
  value and how often it is best across replicates; and the difference
  between the best and the worst value with its interval. That difference,
  sorted across dimensions, is the sensitivity summary. Its interval is the
  bootstrap distribution of one fixed contrast, so it can include zero. A
  bootstrap of the range itself would be biased upward by noise.
- **Elo–cost frontier over every searching GNN configuration** (depth
  family, cognition agents, ablations, every sweep point): the
  configurations that no other beats at equal or lower cost.
- **Depth against width:**
  - one more ply at equal beams and doubled beams at equal horizon, each with
    its Elo gain, interval, `P(gain > 0)`, cost ratio and Elo per doubling of
    cost;
  - width-scaling fits within each horizon;
  - the Elo–cost frontier;
  - a pooled law over h1, h2 and every grid cell,
    `Elo = a + b log10 N + c (log10 N)^2`, where `N` is positions evaluated per
    move and `c < 0` indicates diminishing returns. E15 compares this law
    with linear, saturating power-law and logistic forms on the same points
    ([scaling.md](scaling.md)).

## Figures

| Name | Shows |
|---|---|
| `dimension_sweeps` | one panel per dimension: Elo against the swept value, declared value marked |
| `dimension_sensitivity` | best minus worst value of each dimension, with intervals |
| `efficiency_frontier` | every searching configuration on the Elo–cost plane and the frontier |
| `grid_cost_plane` | the depth × width grid on the Elo–cost plane with the frontier and pooled fit |
| `grid_contrasts` | Elo gained by one more ply and by doubled beams, with cost ratios |

## Manuscript tokens

Every rating, interval, contrast, sweep point and sensitivity range in the
receipt is bound to a manuscript token automatically. The token families in
[`../manuscript/tokens.json`](../manuscript/tokens.json) are expanded by
`scripts/manuscript/bind_tokens.py`, so adding a player or a sweep point adds
its tokens at the next bind without hand-editing. One example per family:

- `E14_SWEEP_EPISTEMIC_GNN_H2_EPI16_ELO` is the rating of `ω = 16`.
- `E14_DEPTH_GNN_H4_B4_GAIN` is the Elo gained from h3 to h4 at beams 4/4.

## Limitations

- One dimension moves at a time around the declared model, so interactions,
  for example epistemic weight at greater depth, are not measured here. E16
  crosses depth with epistemic weight, evaluation preference and
  future-choice precision ([interactions.md](interactions.md)).
- Points are internal ratings in a closed pool; the anchors fix the scale
  locally. Points that meet only three or four anchors have wider intervals
  than E12's round-robin players.
- Deterministic agents yield one game per opening and colour, so intervals
  describe variation over the opening suite, not repeated play.
- The epistemic term concerns the opponent's type. Against the GNN anchors,
  whose behaviour no declared type matches exactly, information about type
  is worth less than against the typed opponents. E17
  ([probing.md](probing.md)) measures what the weight buys against typed
  opponents of graded distinguishability.
- Wall-time costs depend on the machine's load; positions evaluated do not.

```bash
uv run --locked --no-sync python scripts/run_experiments.py --only E14   # after E12
uv run --locked --no-sync python scripts/make_figures.py --only dimension_sweeps,dimension_sensitivity,grid_cost_plane,grid_contrasts
```

Games are written to `output/tournament/dimension_games.jsonl` and the joint
bootstrap replicates to `output/tournament/dimension_bootstrap.json`.
