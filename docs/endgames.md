# Exact endgames (M2 KPK, M3 KRK, M4 KQK)

Three exact, tablebase-verified active inference models cover king and pawn,
king and rook, and king and queen against a lone king. Each is a GNN document
(tiers T-B and T-C) whose tablebase is a digest-pinned sidecar.

## Rules and solution

- **Raw index.** A position is `((stm*64 + wk)*64 + bk)*64 + x`, where `stm` is
  the side to move (0 White) and `x` is White's extra piece. That gives 524,288
  raw indices per endgame.
- **Move generation.** `gnn_chess.endgames.movegen` generates moves for all raw
  indices at once with NumPy tables. It is checked differentially against the
  full rules oracle (`tests/test_endgames.py`): on seeded samples the legal
  move sets, the successor positions (including promotions into the KQK and
  KRK tables, and draws by capture or minor promotion) and the mate/stalemate
  verdicts must equal the oracle's.
- **Retrograde solution.** `gnn_chess.endgames.solve` computes WDL (White's
  side) and DTM in plies with optimal play: mate is 0, and a White-to-move mate
  in *n* has DTM 2n − 1. KPK promotions continue in the KQK or KRK table, so
  DTM counts plies through the promotion. Bishop and knight promotions, and the
  capture of the lone piece, are draws. The fifty-move rule is ignored, as in
  classical DTM tablebases.
- **Canonical positions.** Representatives are the minimum raw index over the
  symmetry orbit: all 8 board symmetries without a pawn, and only the file
  mirror with one.

Measured with `uv run --locked --no-sync python -m gnn_chess.endgames.build`
(the three tables solve in 3.0–3.8 s across runs on the 4-CPU development container):

| Endgame | Canonical positions | White to move: wins / draws | Black to move: losses / draws | Longest White-to-move mate |
|---|---:|---:|---:|---|
| KQK | 46,137 | 18,081 / 0 | 25,160 / 2,896 | 19 plies (mate in 10) |
| KRK | 50,015 | 21,959 / 0 | 25,260 / 2,796 | 31 plies (mate in 16) |
| KPK | 165,676 | 62,480 / 19,184 | 48,802 / 35,210 | 55 plies through promotion |

The KQK and KRK maxima match the literature values (mate in 10 and in 16).
They are checked as golden values in tests and in the family conformance check.

## Sidecars (tier T-B)

`gnn_chess.gnn.sidecar` writes a byte-deterministic file. It has a magic
line, one line of canonical JSON describing the arrays, and then the raw
little-endian arrays. There are no timestamps and no compressor version, so a
rebuild reproduces the bytes. `python -m gnn_chess.endgames.build --check` (a
slow test) confirms this.

Each endgame stores its canonical indices (`uint32`), WDL (`int8`), DTM
(`int16`) and legal-move count (`uint8`): 0.37 MB (KQK), 0.40 MB (KRK) and
1.33 MB (KPK). The GNN document pins the sidecar with
`chess:sidecar_sha256`, and the manifest pins the document, so custody runs
from the manifest to the tablebase.

## The GNN models

| Model | States (canonical White-to-move with a move, + WIN/DRAW/FORFEIT) | Move slots | Horizon (moves) |
|---|---:|---:|---:|
| `endgame_kqk_m4` | 18,084 | 35 | 12 |
| `endgame_krk_m3` | 21,962 | 22 | 18 |
| `endgame_kpk_m2` | 81,665 | 12 | 30 |

- **State and controls.** The hidden state is the canonical position, observed
  exactly. A control is a slot in the canonical position's sorted-UCI move list.
- **Transitions.** `B_f0` is derived by composing the rules with the declared
  defender policy. In the document the defender is tablebase-optimal: it
  maximises distance to mate and prefers any draw.
- **Cost per step.** Every step costs `−ln σ(C_m1)` of its outcome
  observation, with `C_m1 = (ongoing 0, win 8, draw −8, forfeit −16)`.
  Absorbing outcomes keep accruing their cost, so a sooner mate costs less.
- **What is excluded.** As in the full-board model, the state information gain
  is excluded from `G` (`state_information_gain: excluded`).
- **Planning.** `gnn_chess.endgames.exact.plan` runs backward induction of the
  sophisticated EFE over all states at once, with CSR arrays.
- **Acting in real positions.** The agent maps a real position to its canonical
  frame, chooses the minimum-`G` slot (ties by sorted UCI), and maps the move
  back.
- **KPK ends at promotion.** The KPK model's episode ends at promotion. A
  queen or rook promotion is absorbed as WIN or DRAW according to the KQK or
  KRK tablebase entry of the resulting position (the bootstrap value of SPEC
  §12.5). In play, the M4 or M3 agent takes over.

The registered family check (`gnn_chess.endgames.binding.conformance_endgame`)
verifies:

- the sidecar digest and schema;
- every recorded statistic, the state and slot counts, and the horizon;
- the golden maxima, and the digests of the endgame and main oracle sources;
- for 150 seeded canonical positions, that the stored WDL and DTM satisfy the
  Bellman equations of the retrograde solution and that the stored move count
  equals the full oracle's.

## Experiments

E2 (KPK through promotion) and E3 (KRK and KQK regret against the optimal
distance to mate, varying the assumed defender, precision and horizon) are
registered in `gnn_chess.experiments`. Their numbers are in
[results.md](results.md). The quick-mode runs during development showed a
pattern worth reading the full numbers for: the agent that assumes a uniform
defender mates an optimal KRK defender far less often than the document's
tablebase-optimal defender model does.
