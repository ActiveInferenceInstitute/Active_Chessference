# Ratings and compute scaling

Experiments E12 and E13 rate the repository's agents against each other and
ask how strength grows with the compute a decision uses. The numbers are in
[results.md](results.md) (sections E12 and E13) and the figures in
[figures.md](figures.md). This page states the protocol and how to read them.

All ratings are **internal**: Bradley–Terry strengths of a closed pool of
agents, put on the Elo scale and anchored at the uniformly random player
(`random = 0`). They are not FIDE ratings, not engine-list ratings, and not
comparable with either. A gap of 400 points means the stronger player is
expected to score 10:1 against the weaker one inside this pool.

## Players

| Group | Players | What varies |
|---|---|---|
| Baselines | `random`, `greedy` | Uniform legal move; one-ply material capture |
| Typed opponents | `typed-materialist`, `typed-positional`, `typed-tactician` | Boltzmann samplers of the full-board model's opponent types (β = 3) |
| Depth family | `gnn-h1` … `gnn-h4` | Planner horizon 1–4 plies; beams narrow with depth (h3: 4/4, h4: 2/2) |
| Cognition family | `gnn-meta`, `gnn-hier`, `gnn-tom` | M7 metareasoning, M8 hierarchy, M11 theory of mind |
| Ablations | `gnn-kl8`, `gnn-noepi` | KL risk with state information gain (A1); no opponent-type information gain |

Every GNN player is bound from a parsed, manifest-checked GNN document; the
registry ([`../src/gnn_chess/rating/players.py`](../src/gnn_chess/rating/players.py))
changes only declared settings.

## Protocol

- **Openings.** Eight fixed lines (Italian, Ruy Lopez, Najdorf, French,
  Caro–Kann, Queen's Gambit Declined, King's Indian, English), parsed by the
  oracle. Every pairing plays every opening with both colours, so 16 games per
  pairing and no colour imbalance.
- **Pairings.** A full round robin of the nine core players (baselines, typed
  opponents and the depth family), plus each cognition and ablation player
  against three anchors (`gnn-h1`, `gnn-h2`, `typed-tactician`).
- **Adjudication.** A game still running 80 plies after the opening is
  adjudicated: a material lead of at least 3 pawns (P 1, N 3, B 3.25, R 5,
  Q 9) wins, anything less is a draw. Adjudicated games are flagged, and E12
  reports the ratings again without them and with all of them scored as draws.
- **Determinism.** Seeds derive from the pairing, colour and opening. The GNN
  agents are deterministic (MAP move selection), so their variance across games
  comes from the openings and the stochastic opponents, not from sampling
  their own moves.
- **Compute.** Each move is measured as positions evaluated (calls of the
  feature encoder), legal-move generations in the planner, and wall seconds.
  The greedy player uses material only and evaluates no feature vectors; the
  random player evaluates none.

## Statistics

- **Model.** Bradley–Terry (Bradley and Terry, 1952): player *i* scores
  against *j* with probability `g_i / (g_i + g_j)`. Draws count as half a win
  for each side. Strengths are fitted by minorisation–maximisation (Hunter,
  2004) and reported as `400 log10(g_i / g_random)`, the logistic Elo scale
  (Elo, 1978).
- **Regularisation.** One virtual draw per pairing keeps a perfect record
  finite. It shrinks extreme ratings slightly toward their opponents; the
  `Score` column counts real games only.
- **Intervals.** 1000 bootstrap replicates resample games with replacement
  within each pairing (a stratified bootstrap; Efron and Tibshirani, 1993) and
  refit. Intervals are the 2.5 and 97.5 percentiles. `LOS vs next` is the
  fraction of replicates in which a player outrates the next one down, ties
  counting half.
- **Scaling.** E13 fits `Elo = a + b log10(cost per move)` by weighted least
  squares, weighting each player by the inverse bootstrap variance of its
  rating. The slope interval refits the line on every bootstrap replicate, so
  it carries the rating uncertainty, not only the scatter about the line. Fits
  are reported for the depth family (cost as positions evaluated and as
  seconds, and Elo per ply of horizon) and for all GNN configurations.
  `Elo per doubling` is `b log10 2`. E15 asks whether a line is the right
  form at all, on E14's joint ratings ([scaling.md](scaling.md)).
- **Marginal steps.** For each extra ply, E13 reports the rating gain over
  the next shallower player with a paired bootstrap interval (the replicates
  are refitted on the same resampled games, so differences are paired), the
  probability that the gain is positive, the gain per doubling of positions
  evaluated, the probability that this gain per doubling is smaller than the
  first step's, and the deeper player's score in their direct games. A
  straight line through four points can hide curvature; these steps show it.
- **Cost model.** For the depth family, E13 compares measured positions per
  move with the beam recursion `N1 = b`, `N2 = b b'`,
  `N3 = b (b' + R (b' + B))`, `N4 = b (b' + R (b' + B b'))`, where `b` is the
  measured legal-move count at the root, `b'` the measured reply count, and
  `B`, `R` the declared agent and reply beams.

## Reading the scaling result against prior work

Self-play experiments with full-width alpha-beta programs reported roughly
200–250 rating points per extra ply at depths of about 3–8 plies, with no
significant diminishing returns in that range (Thompson, 1982). Heinz (1998)
found no conclusive decline in best-move changes up to 14 plies; diminishing
returns at greater depths were later found with 95% confidence in self-play
between versions of Fritz 6 searching 5–12 plies (Heinz, 2001). Jones (2021)
found that, for AlphaZero-style agents on Hex, strength rises roughly linearly
in the logarithm of compute until it saturates, and that training and test-time
compute trade off against each other.

The depth family here sits in a different regime, so only the form of the
relation is comparable, not its size: horizons of 1–4 plies, beams that narrow
with depth, a hand-declared expected-free-energy evaluation over a few
features, at most a few thousand positions per move, and a pool whose weakest
members are random and greedy players. A per-ply gain here measures what
deeper EFE planning buys this model, not what search buys chess programs in
general.

## Limitations

- Internal, closed-pool ratings; the scale depends on who is in the pool.
- A pairing of two GNN agents is deterministic (both select the MAP move), so
  each opening and colour is one fixed game and the interval describes
  variation over the opening suite, not over repeated play. The greedy player
  breaks ties with a seeded shuffle and the typed players sample, so their
  games vary with the seed.
- Bradley–Terry assumes transitive strengths; the score matrix in E12 shows
  where the pool departs from that.
- Material adjudication at a fixed ply cap decides every game that reaches
  it; E12 counts those games and its sensitivity table shows how much they
  move the ratings.
- Sixteen games per pairing leaves wide intervals. Ratings whose intervals
  overlap are not separated.
- The depth family narrows its beams as the horizon grows (h3 keeps 4 agent
  moves and 4 replies, h4 keeps 2 and 2) to stay tractable, so the per-ply
  slope mixes the gain from depth with the loss from width. The fit against
  positions evaluated is the cleaner compute axis.
- Four depth points and their correlated ratings make the slope interval wide;
  a line through them is a summary, not evidence of a law.
- Wall-time costs depend on the machine and its load; positions evaluated do
  not.

## Reproduce

```bash
uv run --locked --no-sync python scripts/run_experiments.py --only E12,E13
uv run --locked --no-sync python scripts/make_figures.py
```

`--quick` runs a four-player, twelve-game version in seconds. Games are written
to `output/tournament/games.jsonl` (one JSON record per game, with moves in
UCI and per-side compute) and bootstrap replicates to
`output/tournament/bootstrap.json`. While the tournament runs, each finished
game is appended to `games.partial.jsonl`; rerunning after an interruption
resumes from it and E12 reports how many games were resumed.

## References

- Bradley, R. A. and Terry, M. E. (1952). Rank analysis of incomplete block
  designs: I. The method of paired comparisons. *Biometrika* 39(3/4), 324–345.
- Efron, B. and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*.
  Chapman & Hall.
- Elo, A. E. (1978). *The Rating of Chessplayers, Past and Present*. Arco.
- Heinz, E. A. (1998). DarkThought goes deep. *ICCA Journal* 21(4), 228–244.
- Heinz, E. A. (2001). New self-play results in computer chess. In
  *Computers and Games (CG 2000)*, LNCS 2063. Springer.
  doi:10.1007/3-540-45579-5_18.
- Hunter, D. R. (2004). MM algorithms for generalized Bradley–Terry models.
  *The Annals of Statistics* 32(1), 384–406.
- Jones, A. L. (2021). Scaling scaling laws with board games.
  arXiv:2104.03113.
- Thompson, K. (1982). Computer chess strength. In *Advances in Computer
  Chess 3*. Pergamon.
