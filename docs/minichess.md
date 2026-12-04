# Gardner minichess (family M1)

## Rules

`gnn_chess.variants.minichess` is a generic W x H chess rules engine. Its
default variant is Gardner's minichess on a 5 x 5 board, using the rule set of
Mhalla and Prost, "Gardner's Minichess Variant is solved" (arXiv:1307.7118,
2013, §1):

- the start position is the standard one without the three king-side pieces,
  `rnbqk/ppppp/5/PPPPP/RNBQK w - - 0 1`;
- classical chess rules apply, without two-square pawn moves, en passant or
  castling;
- promotion is to queen, rook, bishop or knight;
- stalemate and insufficient material are draws, and the engine also
  adjudicates the fifty-move rule and threefold repetition
  (`history_policy: oracle_adjudicated`).

The same paper reports that this variant is a draw under perfect play
(weakly solved). Other descriptions of "Gardner's minichess" allow
two-square pawn moves, en passant and castling. This engine follows the rule
set whose game-theoretic value is established, and states it in the document
(`chess:rules`).

## Correctness evidence

- **8 x 8 differential.** Configured as 8 x 8 with two-square pawn moves and
  the full promotion set (`STANDARD_8X8`), the engine returns exactly the
  standard oracle's sorted legal moves on every sampled position that has no
  castling rights and no en passant square
  (`tests/test_minichess.py::test_generic_engine_matches_standard_oracle_on_8x8`).
- **Perft.** The Gardner start position gives 7, 53, 506, 4775 (depths 1–4).
  No published reference was found, so these counts are labelled
  self-computed (`chess:perft_provenance=self_computed`). An independent naive
  generator, which brute-forces every from/to/promotion triple and rejects moves
  that leave the king capturable, reproduces depths 1–3 in the fast suite and
  depth 4 in the slow suite.
- **Symmetry.** Every evaluation feature is antisymmetric under the colour flip.

## The M1 GNN model

`minichess_gardner_m1.gnn.md` mirrors the full-board model on 25 squares:

| Component | Declaration |
| --- | --- |
| Board | square factors `s_f0..s_f24` (13 values) observed through the tied `A_sq` |
| Bookkeeping | side to move `s_f25`; halfmove clock in tens `s_f26` |
| Opponent type | `s_f27` (uniform, materialist, positional, tactician) with Boltzmann reply likelihood `A_m27` |
| Outcome | `s_f28` with outcome preferences `C_m28 = (-8, 0, 8)` |
| Evaluation readout | `o_m29` with linear preference `C_m29` |
| Transitions | `B_board`, the handle of the rules oracle, whose source digest is `chess:rules_oracle_hash` |

The evaluation uses five features: material, piece-square, mobility, threats
and mop-up. The conformance check (family `M1`) compares the declaration with
the engine:

- geometry, start FEN and square labels;
- square values and factor cardinalities;
- feature names and the shape of `W_opp`;
- the rules digest;
- perft at depths 1–3, recomputed;
- column-stochasticity of every inline likelihood.

## The agent and the generic planner

`MinichessAgent` is bound from the parsed document. It plans with
`gnn_chess.aif.generic_planner.GenericPlanner`, which runs the full-board
planner's recursion against a small `GameRules` protocol. Run with
`StandardRules`, the generic planner reproduces `Planner` exactly (same moves,
G values and policy probabilities;
`test_generic_planner_reproduces_full_board_planner`). It therefore runs the
same objective, while the full-board planner is left unchanged.

Measured games against baseline movers are in [results.md](results.md)
(experiment E1m).
