# Exact solutions for Hexapawn and chess endgames {#sec:exact}

## Hexapawn and exact backward induction {#sec:hexapawn}

Hexapawn has {{E1_REACHABLE}} reachable positions. The model for the agent playing a given
colour has one hidden factor: the positions where that colour is to move, plus
three absorbing outcomes (WIN, LOSS, FORFEIT). Controls are slots in the
sorted legal-move list. The opponent belongs to the environment and moves
uniformly at random, which is a theory of mind of depth zero. A slot beyond the
legal list leads to FORFEIT, so every `B` slice is column-stochastic without
mass repair, and the runtime legality mask never selects such a slot. Every
tensor is derived from the Hexapawn rules and written inline; conformance
re-derives them and requires bit-for-bit equality.

The agent plans by exact backward induction of the sophisticated expected free
energy:

$$
G_\tau(u \mid s) = \sum_m \Big[ D_{\mathrm{KL}}\big[Q(o_m \mid u)\,\Vert\,\sigma(\mathbf{C}_m)\big] + \mathbb{E}_{Q(s' \mid u)} \mathrm{H}[\mathbf{A}_m] \Big]
+ \mathbb{E}_{s' \sim \mathbf{B}(\cdot \mid s, u)} \sum_{u'} Q_{\tau+1}(u' \mid s')\, G_{\tau+1}(u' \mid s')
$$ {#eq:exact}

Because an absorbing WIN accrues its preference at every remaining step, the
agent prefers faster wins. In every state where its colour has a forced win,
the minimum-$G$ move preserves the win under both the uniform- and
perfect-opponent models checked here. This agreement with the solved value
is a check on the declared recursion in this enumerated game. The black
agent wins {{E1_BLACK_PERFECT_WINS}} of
{{E1_GAMES}} games against a perfect White and {{E1_BLACK_UNIFORM_WINS}} of
{{E1_GAMES}} against a uniform one. The white agent wins
{{E1_WHITE_PERFECT_WINS}} of {{E1_GAMES}} against a perfect Black, which is
the theoretical value because Hexapawn is a second-player win
[@gardner1962hexapawn]; @fig:hexapawn shows all four match-ups.

The policy behind those results is laid out in @fig:hexapawn-policy, which
gives the expected free energy of every legal-move slot in every state where
Black decides. Dark cells are moves that let the opponent force a loss. Where
several slots share the lowest value they lead to equally fast outcomes under
the model, and the agent takes the first.

![Exact Hexapawn policy for Black (M0): the expected free energy $G$ (nats, shading) of each legal-move slot in each Black decision state at the first planning step, from exact backward induction; the chosen minimum-$G$ slot is marked in bright red and slots beyond the legal list are hatched. Rows are positions in compact board notation, split over two columns. The values are those of the declared model, not estimates.](../../output/figures/hexapawn_policy.png){#fig:hexapawn-policy}

![Exact Hexapawn agents (M0) against a uniform and a perfect opponent, {{E1_GAMES}} games per bar; grey bars are against the uniform opponent and black bars against the perfect one. Because Hexapawn is a second-player win, the black agent wins every game and the white agent's empty bar against perfect play is the solved value, not a failure.](../../output/figures/hexapawn_results.png){#fig:hexapawn}

## Endgames with tablebases (M2–M4) {#sec:endgames}

Retrograde analysis [@thompson1986retrograde] solves KQK, KRK and KPK exactly
with a vectorised move generator. That generator agrees with the general rules
oracle on sampled positions, successors, promotions and terminal verdicts.
Symmetry reduces the tables to {{TB_KQK_POSITIONS}}, {{TB_KRK_POSITIONS}} and
{{TB_KPK_POSITIONS}} canonical positions. The longest White-to-move mates are
{{TB_KQK_MATE}} moves in KQK and {{TB_KRK_MATE}} in KRK; both are the
literature values and serve as golden checks. In KPK, {{TB_KPK_WHITE_WINS}} of
{{TB_KPK_WHITE}} White-to-move positions are wins. The distribution of mate
lengths over the won positions shows how the three endings differ in
difficulty (@fig:endgame-dtm). KQK mates are short and tightly bunched, KRK
mates spread over a longer range, and KPK mates, which must promote the pawn
first, have the longest tail.

![Distance to mate in the solved tablebases (M2–M4): the number of canonical won White-to-move positions at each mate-in-$n$, for KQK, KRK and KPK, with each panel's title giving its counts of wins and, for KPK, draws. Exact counts from retrograde analysis.](../../output/figures/endgame_dtm_histograms.png){#fig:endgame-dtm}

The tables are tier-T-B sidecars: byte-deterministic files whose SHA-256 the
GNN document records, which the manifest in turn pins. Each endgame model's
hidden factor is the canonical White-to-move position, plus absorbing WIN,
DRAW and FORFEIT states; its controls are legal-move slots. The defender is
modelled as tablebase-optimal: Black prefers a draw when one is available
and otherwise maximises the distance to forced mate, while White
minimises it. The agent plans by exact sparse backward induction of
@eq:exact under the chosen defender policy and finite horizon. With its own
model, the agent mated in {{E3_KRK_OPT_WINS}} of {{E3_POSITIONS}} KRK and
{{E3_KQK_OPT_WINS}} of {{E3_POSITIONS}} KQK positions against the optimal
defender, with mean regret {{E3_KRK_OPT_REGRET}} moves relative to the
tablebase distance. On {{E2_POSITIONS}} KPK positions its result class (win,
or not a win) agreed with the tablebase in {{E2_AGREE}}, with mean regret
{{E2_REGRET}} moves to a winning promotion. Model misspecification matters: an
agent that assumes a uniformly random defender mated the optimal KRK defender
in only {{E3_KRK_MISSPEC_WINS}} of {{E3_POSITIONS}} positions.
The failures are broken down by the assumed defender, the precision and the
horizon in @fig:endgame-failures.

![Share of sampled KQK and KRK starts without a mate against the tablebase-optimal defender (E3). Each group compares the agent's assumed defender, own-choice precision, and full or half planning horizon. With the correct defender model and full tested horizon, the observed failure share is zero. Some half-horizon configurations fail even with that defender model, particularly in KRK. The zero labels represent observed results.](../../output/figures/endgame_mate_failures.png){#fig:endgame-failures}
