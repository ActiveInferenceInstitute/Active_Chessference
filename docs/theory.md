# EFE formulation

## Exact models (M0)

`gnn_chess.aif.exact.plan` runs backward induction of the sophisticated EFE
over the declared horizon:

```text
G_τ(u|s) = Σ_m [ KL(Q(o_m|u) ‖ σ(C_m)) + E_Q(s'|u) H(A_m) ] + E_{s'~B(·|s,u)} Σ_u' Q_{τ+1}(u'|s') G_{τ+1}(u'|s')
Q_τ(u|s) = σ(ln E − γ G_τ(u|s)), restricted to the legal slots of s
```

This is the full form: both modalities (position and outcome) carry KL risk,
and an absorbing `WIN` accrues its preference at every remaining step, so the
agent prefers faster wins. Measured on Hexapawn ([results.md](results.md)), the
black agent wins every game against uniform and perfect opponents, and in every
state with a forced win the minimum-`G` move preserves the win (the minimax
limit of SPEC §12.3), both under the uniform-opponent model and under a
perfect-opponent model (`tests/test_hexapawn.py::test_minimax_limit`).

## Full-board model (M5+M6)

The planner minimises

```text
G(u) = E_Q(o_m69|u)[−ln σ(C_m69)] + E_Q(o_m70|u)[−ln σ(C_m70)] − I(s_f68 ; o_m68 | u) + E_r[Σ_u' Q(u') G(u')]
```

Here `Q(o_m69|u)` is the mixture over the opponent's replies of the outcome
model at the horizon (logistic in the agent's evaluation; exact at terminal
positions), `o_m70` is the evaluation readout, and the information gain is
about the opponent type. Two choices differ from the SPEC §9.2 placeholders and
from naive KL risk. Both were made after measuring failures, using the
positions in `tests/test_agent.py`.

### 1. Sharp outcome preferences (±8, not ±2)

With `C = (−2, 0, 2)`, `σ(C)` puts 11.7% on a draw, and the KL risk of a
certain win (0.143 nats) exceeds that of a 97.5% win (0.087 nats). The agent
then played `Ra5` instead of the mate `Ra8#` in `6k1/5ppp/8/8/8/8/5PPP/R5K1 w`.
At ±2 the epistemic term (about 0.9 nats when a queen hangs) also outweighed
winning a queen: the agent played `Qd3` instead of `Bxg5`. At ±8 both
positions are solved. The general cause is that KL to a soft target rewards
outcome entropy; sharper preferences shrink that reward relative to pragmatic
value.

### 2. Expected cost instead of KL risk, and an evaluation readout

Even at ±8, once the outcome forecast saturates (p(win) ≈ 0.99999) the KL risk
of different moves differed by less than 1e-7 and was not monotone in p(win).
The shape of the tiny loss and draw tails dominated, and the agent shuffled
pieces in won positions without mating: with KL risk and the mop-up feature
alone, three of four games against a random mover reached the 200-ply limit.
Two changes fixed this:

- **Expected cost.** `G` uses `E_Q[−ln σ(C)]`, the pragmatic term, which is
  linear in the outcome probabilities. KL risk is `expected cost − H(Q(o))`,
  and the subtracted entropy, together with ambiguity, is the *state
  information gain*: information about which next board the opponent's reply
  produces. The model declares `state_information_gain: excluded`. This follows
  SPEC §12.4's own reading, that in fully observed models the epistemic term
  reduces to opponent-type (parameter) information gain. The excluded quantity
  is still reported (`outcome_entropy`, `risk`) for every move, and a document
  can switch it back on with `state_information_gain: included`.
- **Layered evaluation preference** (SPEC §9.1). `o_m70` keeps won positions
  ordered after the outcome forecast saturates, and an endgame "mop-up"
  feature (drive the losing king to the rim) gives that ordering a direction.

With these changes the agent mates the random mover in all four of the same
games (13–57 plies) and beats the greedy-material baseline.

### 3. The readout must not clip

The ablation A1 ([results.md](results.md)) compares four variants: KL risk with
`C = ±2`, KL risk with `C = ±8`, expected cost with `C = ±8`, and the declared
model. It uses the two diagnostic positions and a conversion test from K+Q+R
against a lone king. The first version of the declared readout spanned only
±10 pawns, and K+Q+R vs K is +14, so the readout preference was flat exactly
where the agent needed it. The readout now spans ±40 pawns (161 bins), which no
material balance exceeds. A1 records the current outcome of each variant.

### What the epistemic term does

`I(s_f68 ; o_m68 | u) = H(Σ_k q_k L_k) − Σ_k q_k H(L_k)` is largest for moves
whose replies the opponent types would choose differently, for example leaving
a piece en prise that a materialist takes and a uniform mover ignores. It falls
to zero once the posterior concentrates, so probing happens early and costs
pragmatic value only when moves are otherwise close. The ±8 scale sets that
exchange rate; it is a declared assumption, not a fitted value.

## Claims not made

- No equivalence with published sophisticated inference beyond the bounded
  recursion described in `aif/planner.py`. For horizons above 2 the reply
  expectation is truncated to a beam (`reply_beam`), and the agent's own
  continuation is restricted to `beam_width` candidates ranked by evaluation.
- No external strength claim. E12–E14 estimate Elo only within a closed pool
  of these agents and simple baselines ([ratings.md](ratings.md),
  [dimensions.md](dimensions.md)); the ratings are not anchored to FIDE,
  engine lists or any public scale (SPEC §18.2).
- The leaf mate check is exact after the agent's move. After the opponent's
  reply it detects mate only when the agent is in check, so a stalemate there
  can be missed (the documented cost of not generating every leaf's moves).
