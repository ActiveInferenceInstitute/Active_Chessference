# GNN models

All documents are packaged under `src/gnn_chess/models/`, listed in the
pin's `spec_files`, digest-checked against `manifest.json`, and parsed by the
pinned upstream parser (GNN v6.0.0). Each carries a `ChessBinding` section of
`chess:key=value` lines. The upstream parser passes the section through
unchanged; this was checked with the pinned parser, as SPEC §6.2 requires.

The four declarations below illustrate the Hexapawn, strategic exemplar and
full-board models. For the complete inventory, use the [package manifest](../src/gnn_chess/models/manifest.json),
[manuscript catalogue](../manuscript/20_supplement_models.md), or
[model explorer](../output/web/model_explorer.html).

| Model | Family | Tier | Origin | Hidden state | Controls |
|---|---|---|---|---|---|
| `hexapawn_m0_white` | M0 | T-A | generated | 33 positions + WIN/LOSS/FORFEIT | 4 legal-move slots |
| `hexapawn_m0_black` | M0 | T-A | generated | 37 positions + WIN/LOSS/FORFEIT | 4 legal-move slots |
| `strategic_regime` | exemplar | T-A | authored (SPEC Appendix A) | worse/equal/better | consolidate/maintain/attack |
| `full_board_m5` | M5+M6 | T-C | generated | 64 squares × 13, side, castling (16), en passant (9), clock (11), opponent type (4), outcome (3) | `num_legal_moves` (sorted UCI) |

## M0 Hexapawn

Every tensor is inline and derived from the Hexapawn rules oracle by
`gnn_chess.generate.hexapawn.derive`. The opponent is part of the environment
(theory-of-mind depth 0) and moves uniformly at random. A control slot beyond
the legal list leads to `FORFEIT`, so every `B` slice is column-stochastic
without mass repair; the runtime legality mask is the hard prior that keeps the
agent from choosing such a slot. `chess:states` lists the state order, so the
document is self-describing.

Conformance: the validator re-derives every tensor from the oracle and
requires bit-for-bit equality with the parsed document. Numbers are emitted as
shortest round-trip decimals.

## Strategic exemplar

This is the SPEC Appendix A model. It keeps its action-major `B` and declares
`b_tensor_order: action_next_state_previous_state`.
`gnn_chess.gnn.binding.canonical_b` permutes it to `[next, previous, action]`
and checks column-stochasticity. The upstream extractor reports the same
orientation (`detected_order` equals the declared order, with no contradiction).

## M5+M6 full board

- **Board.** `s_f0..s_f63` are the 64 squares, each observed through one tied
  likelihood `A_sq` (13×13 identity). A confusion matrix in its place gives the
  perceptual model (M10) without changing any other declaration.
- **Rules.** `B_board[num_legal_moves]` is a declared handle for the oracle
  (`chess:transition=oracle(deterministic_rules,pure,illegal_action=refuse)`).
  `chess:rules_oracle_hash` records the SHA-256 of the oracle's sources and
  `chess:perft` records the reference counts the oracle must reproduce.
- **Opponent.** `s_f68` is the type (uniform, materialist, positional,
  tactician), stationary (`B_f68` identity), with prior `D_f68`. The reply
  `o_m68` has likelihood `A_m68`, computed over the legal replies as
  `softmax(beta_opp[k] · W_opp[k] · features)`.
- **Preferences.** `s_f69` is the eventual outcome (loss, draw, win), observed
  as `o_m69` with `C_m69 = (-8, 0, 8)`. `o_m70` is a 161-bin evaluation readout
  (`eval_bins` from −40 to +40 pawns, wide enough that no material balance
  clips it) with linear log preference
  `C_m70 = 0.3 · eval_bins`.
- **Planner hints** (`ModelParameters`): `horizon_plies: 2`, `beam_width: 4`,
  `reply_beam: 4`, `candidate_limit: 0` (all legal moves),
  `state_information_gain: excluded`.

Symbolic dimensions (`num_legal_moves`, `num_board_states`) are declared with
their concrete type-checking bounds in `StateSpaceBlock` and parsed by the
upstream parser as named references where tensors use them. They are the
SPEC's open question on dynamic action sets, expressed in today's syntax
rather than as an extension section.

Conformance (`check_full_board`): the factor cardinalities equal the encoder,
the square, value and en passant labels equal the encoder, the feature list
equals the feature module, the oracle digest equals the installed sources, the
perft counts equal the reference, `W_opp` is `[types, features]`, and every
inline likelihood and transition is column-stochastic.

## What these checks do not prove

A green validator shows that each document is well-formed GNN under the
pinned parser and that the declarations agree with the code. It does not show
that the models are scientifically adequate, that `W_opp`, `beta_opp` or the
preference scales are well chosen (they are declared assumptions, not fitted
values), or that any agent is strong.
