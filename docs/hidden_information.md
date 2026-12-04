# Hidden information: Kriegspiel (M9) and perception (M10)

Chess is fully observable, so SPEC §0.3 locates genuine partial observability
in named sources. These two families make the board itself, or part of it,
a hidden state. In each, the rules oracle supplies the support of the belief,
which keeps the posterior exact.

## M9: blind KRK Kriegspiel

White has a king and a rook and cannot see the Black king. Black sees
everything; it is modelled as a stochastic defender, not as a reasoning
opponent.

### Referee rules (a simplification)

Kriegspiel umpiring conventions differ between clubs and servers. This
repository uses the following rule set, restricted to KR vs K:

1. White *attempts* a move that is possible on White's own view of the board:
   its king and rook only. If the move is illegal on the true board, because
   the king would stand next to the Black king or the rook would pass through
   or land on it, the referee answers **illegal** and White tries again. The
   number of attempts is unlimited but recorded. An attempt known to be
   illegal under the current belief is never made, and no attempt is repeated
   within a turn.
2. A legal attempt is played. The referee then announces **checkmate**,
   **stalemate**, or a **check** with its direction (**rank** or **file**);
   otherwise it says nothing.
3. Black's move is announced only if it captures the rook (**rook captured**;
   the game is then a draw by insufficient material). Black's own illegal
   attempts are not modelled, so White hears nothing from them.

The legality, check, mate and stalemate logic in
`gnn_chess.kriegspiel.rules` is a fast, material-specific form of the rules.
`tests/test_kriegspiel.py` checks it against the general rules oracle on 300
random positions (5,000 in the slow profile).

### Model and inference

`kriegspiel_krk_m9.gnn.md` declares the following:

- `s_f0`: the Black king's square (64 values, hidden).
- `s_f1`, `s_f2`: White's king and rook squares (observed through identity
  `A_m2`, `A_m3`; rook value 64 means captured).
- `o_m0`: the referee's response to an attempt (illegal, silent, check by
  rank, check by file, checkmate, stalemate). Its likelihood `A_m0` is a
  deterministic function of `s_f0` given White's pieces and the attempt.
- `o_m1`: the announcement after Black's move.
- `B_f0`: Black's move under the declared defender model. The king captures
  the rook with probability `p_capture = 0.9` when it can (always if that is
  its only move); otherwise it moves uniformly.
- `o_m4`, `o_m5`: layered confinement readouts with linear log preferences.
  `o_m4` is the area of the rook-bounded rectangle that holds the king (64 if
  the rook is gone) and `o_m5` is the distance between the kings.

The belief is exact. Correction multiplies by the deterministic likelihood of
the referee's message. Prediction pushes the belief through `B_f0`,
conditioned on the announcement. Because the defender model keeps every legal
move in its support, the true square never loses probability mass. E8
reports the smallest mass it received.

The tensors that depend on White's pieces (`A_m0`, `A_m1`, `A_m4`, `A_m5`,
`B_f0`, `B_white`, `D_f0`) have no inline values. `gnn_chess.kriegspiel.tensors`
evaluates them at one placement with the referee and belief code; the heatmaps
and the model explorer show them at the start of E8's first game (Kb8 Rg1, see
[figures.md](figures.md)), and `tests/test_kriegspiel.py` checks that they
reproduce the filter's correction and prediction and the agent's confinement
cost.

### The agent

For each admissible attempt `a`, the agent forms the predicted response
distribution `q(r | a)` and scores

```text
G(a) = sum_r q(r | a) cost_r(a) - H(q(r | a))
```

`cost_r` is the expected negative log preference of the observations that
follow response `r`. For an illegal response these are the current position's
confinement readouts. For a legal one they are Black's predicted reply, the
capture risk and the new confinement. Because the referee is deterministic
given the square, the information gain about `s_f0` is exactly the entropy of
the predicted response. The ablation drops that term. The planning horizon is
one White move.

The preference constants (`lambda_area` 0.08, `mu_distance` 0.8) were chosen
by hand from a 3×3 grid on 20 pilot positions (seeds 1000–1019). E8 uses
seeds from 2000 onward.

### Related work

Bolognesi and Ciancarini (2003), "Computer Programming of Kriegspiel Endings:
The Case of KR vs. K" (Advances in Computer Games 10, pp. 325–342), programmed
this ending, and Ciancarini and Favini (IJCAI 2009, pp. 474–479) applied Monte
Carlo tree search to full Kriegspiel. Both entries are in
[`../manuscript/references.bib`](../manuscript/references.bib) with their
verification sources. This repository's contribution is the exact Bayesian
belief over the hidden king and the information-gain scoring of attempts, not
the endgame itself.

## M10: perception

`perception_m10.gnn.md` is the full-board model with one change: the tied
per-square likelihood `A_sq` is a declared synthetic camera confusion matrix
with noise 0.1 (`gnn_chess.perception.camera`). It works as follows:

- A piece is read correctly with probability `1 − ε`. Otherwise it is read as
  the same piece in the other colour (0.4ε), as a similar shape in the same
  colour (0.4ε, for example pawn↔bishop or queen↔king) or as an empty square
  (0.2ε).
- An empty square is read as a pawn of either colour with probability ε/4
  each.
- `ε = 0` gives the identity, which is M5.

The M10 family check confirms that `A_sq` equals the camera model at the
declared noise and that every other declaration equals `full_board_m5`. The
generator derives the document from the full-board one by exact-once
substitutions.

**Inference.** The oracle enumerates the opponent's legal replies, so the
posterior over the reply is exact:
`P(r | o) ∝ P(r) Π_sq A_sq[o_sq, board_r(sq)]`. Here `P(r)` is the M6
opponent-type mixture. The type update marginalises over the reply:
`q(k) ∝ q(k) Σ_r L[k, r] P(o | r)`. With `ε = 0`, both reduce exactly to the
full-board agent's update (tested).

**Baseline.** The naive decoder reads each square by maximum likelihood, then
takes the legal reply nearest to the decoded board in Hamming distance.

E9 compares the two methods across noise levels on the same noisy readings.
Its numbers are in [results.md](results.md).

## Limitations

- The defender is a stochastic model, not an opponent that reasons about
  what White knows. Black's illegal attempts are silent in this rule set.
- The Kriegspiel agent plans one White move ahead. Mate rates depend on the
  declared confinement preferences, which were hand-chosen on pilot seeds.
- The camera model is synthetic. Its structure (colour and shape confusions)
  is a declared assumption, not a measurement of any real board-recognition
  system.
