# Computational complexity (experiment C1)

C1 answers four questions with deterministic counts. Every number is in
[results.md](results.md) under C1, produced by
`uv run --locked --no-sync python scripts/run_experiments.py --only C1`.
The figures `complexity_ladder`, `complexity_branching`, `complexity_planner` and
`complexity_estimator` are built from the same receipt.

## 1. How large is each model, and what does its tier avoid?

`gnn_chess.complexity.accounting` reads each packaged document with the pinned
parser and reports:

- **joint hidden-state size.** The log10 of the product of the hidden-factor
  cardinalities.
- **declared tensor sizes.** The log10 of the number of entries in each
  declared tensor, and of their sum.
- **inline storage.** The number of inline parameter values (float64), and the
  bytes of any T-B sidecar.
- **dense transition avoided.** For an oracle-tier (T-C) model, the dense
  transition its oracle replaces: `|S|^2 × |U|` over the factors the transition
  handle reads.

Symbolic dimensions are resolved by documented bounds. `num_legal_moves` is
resolved to 218, the largest legal-move count known for standard chess; both the
rules oracle and python-chess return 218 on the record position, which C1
checks. That bound is loose for the 5×5 minichess model. `num_board_states` is
resolved to the joint size of the model's own board factors. The Kriegspiel
model declares `num_attempts` at its type-checking bound of 64.

For the full-board model these give a factor state space of about 10^75.9,
which is larger than the raw 13^64 encoding because of the auxiliary factors,
and a dense transition of about 10^151.9 entries. That is why the transition is
an oracle.

## 2. What does the GNN package itself estimate?

The pinned GNN distribution ships a resource estimator,
`gnn.type_checker.estimation.GNNResourceEstimator`. It reports memory and storage
in KB at its own per-type element widths (4 bytes for float, int and categorical), a FLOP count, a CPU-time estimate at 50 GFLOP/s,
and a graph-complexity summary. C1 runs it on every packaged model after
verifying the parser pin. The estimator is not one of GNN's declared consumer
surfaces, so C1 records its outputs as upstream heuristics and records failures
instead of raising them.

Where both methods measure the same thing they agree up to element width. For
the endgame models the estimator's memory equals the exact dense size of the
declared tensors at 4 rather than 8 bytes. For oracle-tier models the estimator
now reads the bounds the documents declare: `num_legal_moves` 218 and
`num_board_states` the joint board size. It therefore reports the dense size of
the declared readout, about 3.93e+74 KB for the full board and 2.55e+28 KB for
Gardner minichess, within a factor of two of exact accounting's declared dense
size. The `complexity_estimator` figure puts the two side by side, with the
bytes actually stored.

## 3. How branchy is chess, and how long are games?

`gnn_chess.complexity.chess_stats` plays seeded uniform-random games with the
rules oracle. It replays the same moves in python-chess, which is used only at
test time and imported inside the function. It records the legal-move count at
every ply, and the two histograms must be identical. Random games end by rule,
or at a 400-ply cap. Short GNN self-play games (horizon 2, sampled selection,
80-ply cap) give the branching of purposeful play. C1 also reports:

- the effective branching of the reference perft counts, N(d+1)/N(d), which
  experiment V verifies;
- Shannon-style game-tree sizes, written L·log10 b̄.

The `complexity_ladder` figure places these next to the cited magnitudes, each
tied to its bibliography key: Tromp's estimate of legal positions, Shannon's
10^120 and Allis's 10^123.

## 4. What does planning cost?

`gnn_chess.complexity.planner_cost` counts the positions the full-board planner
evaluates per decision, which are its calls to the feature function. It does
this on a fixed seeded position set for each horizon and beam setting, and
compares the counts with the analytic model:

```text
h1: b      h2: b·b      h3: b·(b + R·(b + B))      h4: b·(b + R·(b + B·b))
```

`B` and `R` are the agent and reply beams and `b` is the branching factor. The
model assumes uniform branching and ignores early terminal positions, so it is a
guide rather than a fit. results.md lists, for each setting, the measured mean,
minimum and maximum beside the model evaluated at each position's own root
branching.

## Exact-model scaling

Hexapawn has 135 reachable positions. The endgame tables hold 46,137 (KQK),
50,015 (KRK) and 165,676 (KPK) canonical positions out of 524,288 raw indices
each. Gardner minichess perft grows by an effective branching of 7.6 to 11.0 per
ply over depths 1 to 5 (depth 4 in quick mode). C1 records all of these.

## Limitations

- The GNN estimator's numbers are heuristics with fixed hardware constants, not
  measurements.
- Branching statistics depend on the policy that generates the positions.
  Random play and short GNN self-play give different means, and neither is
  human or engine play.
- The game-tree figure from self-play uses an 80-ply game length by convention,
  as Shannon did, not a measured length.
- Planner cost counts feature evaluations only. It excludes legal-move
  generation and the EFE arithmetic per evaluated position.
- Random games end by rule or at the 400-ply cap, so their length, and the
  game-tree size computed from it, cannot be compared with Shannon's 80 plies.
