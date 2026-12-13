# Belief updates with hidden boards and noisy observations {#sec:hidden}

Two families make part of the board itself hidden. The oracle supplies the
legal hypotheses over which each model normalizes its posterior. Exactness
here refers to enumeration and conditioning within the declared likelihood,
defender policy, and supported states.

## Blind rook endgame: Kriegspiel KR vs K (M9)

White has a king and a rook but cannot see the Black king, and a referee
answers White's attempted moves. The rules are a documented simplification of
Kriegspiel umpiring restricted to this material
[@bolognesi2003kriegspiel; @ciancarini2009kriegspiel]:

- An attempt that is illegal on the true board is announced *illegal*, and
  White tries again.
- A legal move is followed by *checkmate*, *stalemate*, a *check* by rank or
  file, or silence.
- Black's moves are announced only if the king captures the rook, which is a
  draw.

The hidden factor is the Black king's square (64 values). The referee's
likelihood is a deterministic function of that square, given White's pieces
and the attempt. Black's move follows a declared stochastic defender. The
belief is exact: correction multiplies by the referee's likelihood, and
prediction pushes the belief through the defender's transition. Because the
defender keeps every legal move in its support, the true square never loses
probability mass; the smallest mass it received in the experiments was
{{E8_MIN_TRUE_MASS}}.

For each admissible attempt $a$ the agent predicts the referee's response
distribution $q(r \mid a)$ and scores

$$
G(a) = \sum_r q(r \mid a)\, c_r(a) - \mathrm{H}\big[q(r \mid a)\big],
$$ {#eq:kriegspiel}

where $c_r$ is the expected negative log preference of what follows response
$r$. Preferences cover mate, losing the rook, and two layered confinement
readouts: the area of the rook-bounded region that holds the king, and the
distance between the kings. Because the referee is deterministic given the
square, the information gain about the king's square is exactly the entropy of
the predicted response. An attempt the agent expects to be refused can
therefore be worth making.

Against the uniform defender, over {{E8_GAMES}} seeded starts with a cap of
{{E8_MAX_MOVES}} White moves:

- The agent mated in {{E8_EFE_MATES}} games (mean {{E8_EFE_MOVES}} White
  moves), making {{E8_EFE_ILLEGAL}} illegal attempts per game on average.
- The same agent without the information term mated in
  {{E8_ABL_MATES}} games.
- Random admissible attempts mated in {{E8_RND_MATES}} games and lost the rook
  in {{E8_RND_ROOK_LOST}}.

The intervention isolates the referee-information term while holding the
confinement preferences fixed. Its observed benefit is the increase in
mates in this restricted ending, with the declared referee, defender,
and move cap. The resulting belief trace for one seeded game is shown in
@fig:kriegspiel. The identity in @eq:modal-risk-identity explains why
reply entropy equals information gain for this deterministic observation
channel.

![The exact belief over the hidden Black king's square at successive White turns of one seeded blind KR vs K game (M9), on one shared logarithmic colour scale; each panel title gives the number of squares still possible, and the cross marks the true square. The belief never loses the king and contracts from dozens of squares to the first rank as refused attempts and the referee's announcements prune it; this game does not reach mate within the move cap.](../../output/figures/kriegspiel_belief.png){#fig:kriegspiel}

## Perception with a noisy board camera (M10) {#perception-m10}

The perceptual model differs from the full-board model in exactly one
declaration. The tied likelihood `A_sq` becomes a synthetic camera confusion
matrix, with confusions between similarly shaped pieces and between colours,
governed by a noise parameter. The family check verifies that every other
declaration is identical to the full-board document. Given a noisy reading of
the board after the opponent's move, the agent computes the exact posterior
over the opponent's *legal* replies,

$$
P(r \mid o) \propto \sum_k q_k\, P(r \mid s, k) \prod_{\text{sq}} A_{\text{sq}}\big[o_{\text{sq}}, (s \cdot r)_{\text{sq}}\big],
$$ {#eq:perception}

and uses it in the type update. The expression conditions on the preceding
rule state and enumerates its one-step legal replies. An error model for
actual cameras would require measured likelihoods, including any dependence
among square errors. Here the simulation controls the noise and the rules
constrain which joint board changes can explain it. At noise
{{E9_NOISE_HIGH}}, decoding each
square independently and then checking legality identifies the reply in
{{E9_NAIVE_ACC_HIGH}}% of {{E9_MOVES}} opponent moves, while the model-based
posterior over legal replies identifies {{E9_MODEL_ACC_HIGH}}%. The mean
posterior on the opponent's true type is {{E9_NAIVE_TYPE_HIGH}} with the naive
decoder and {{E9_MODEL_TYPE_HIGH}} with the model. The rules of chess act as
the structural prior that makes noisy perception decodable. The confusion
matrix is synthetic and is not measured from any real board-recognition
system. The noise level is swept in @fig:perception.

![Decoding the opponent's reply from a noisy camera (E9, M10): reply identification accuracy (a) and posterior on the opponent's true type (b) against the per-square misread probability. Naive per-square decoding (grey, dashed) degrades quickly; the model's exact posterior over legal replies (charcoal) stays accurate, because the rules of chess act as a structural prior on what the camera can have seen. The confusion matrix is synthetic.](../../output/figures/perception_e9.png){#fig:perception}
