# Scholarship: where each model sits in prior work

The bibliography is [`../manuscript/references.bib`](../manuscript/references.bib).
Every entry records how it was verified, either against a named primary
record or as a standard reference. This page maps that literature onto the
SPEC model families and states what this repository adds, and does not add,
to each line of work.

## Active inference and expected free energy

- **Process theory and the discrete formulation.** Friston et al. (2017),
  *Active inference: a process theory*, and Da Costa et al. (2020), *Active
  inference on discrete state-spaces*, define the categorical POMDP
  (`A`, `B`, `C`, `D`, `E`) that every GNN document here declares. Parr,
  Pezzulo and Friston (2022) give the textbook account.
- **Sophisticated inference.** Friston et al. (2021) recurse the expected free
  energy over future beliefs rather than over fixed policy sequences. The exact
  M0 agent (`aif/exact.py`) is that recursion over enumerated, fully observed
  states. The full-board planner (`aif/planner.py`) is a bounded,
  beam-truncated version of it, and the repository claims no more equivalence
  than its tests show.
- **What the epistemic term is about.** Schwartenbeck et al. (2019) separate
  *hidden-state* exploration (seeking observations that reveal the current
  state) from *model-parameter* exploration (seeking outcomes that inform the
  model). The full-board model declares `state_information_gain: excluded`
  and keeps the information gain about the opponent's type. In
  Schwartenbeck's terms, that is parameter exploration about a stationary
  hidden factor, and it explains why the board, which is fully observed,
  carries no state-exploration value ([theory.md](theory.md)).
- **Where the EFE comes from.** Millidge, Tschantz and Buckley (2021) analyse
  the origins of the EFE and its decomposition. The measured failure of KL risk
  near certainty ([theory.md](theory.md)) is a concrete instance of the
  entropy-seeking component they discuss.
- **Hierarchy (M8).** Friston et al. (2017, *Deep temporal models*) motivate
  nested time scales, with slower levels setting priors for faster ones. M8
  uses this for plan-level beliefs that modulate the tactical evaluation.
- **Tooling.** pymdp (Heins et al., 2022) is the reference Python
  implementation of discrete active inference. GNN (Smékal and Friedman, 2023;
  repository pinned at v6.0.0) is the specification language every model here
  is written in.

## Planning as inference and tree-bounded active inference

- **Control and planning as inference.** Botvinick and Toussaint (2012),
  Kappen, Gómez and Opper (2012), Todorov (2009) and Levine (2018) cast
  action selection as posterior inference; Millidge et al. (2020) trace the
  main difference from active inference to how value enters the generative
  model. The declared full-board objective keeps the shared pragmatic core
  and adds the information gain about the opponent's type.
- **Sophisticated inference and its bounds.** Da Costa et al. (2023) relate
  sophisticated inference to Bellman optimality; Fountas et al. (2020, Monte
  Carlo tree search) and Champion et al. (2022, branching-time active
  inference) bound the tree. The full-board planner is a deterministic beam
  bound of the same recursion. Parr and Friston (2019, generalised free
  energy) and van de Laar et al. (2022, constrained Bethe free energy) divide
  the epistemic and pragmatic terms differently; neither is tested here.
- **Implementations.** Reactive message passing (Bagaev and de Vries, 2023)
  infers on the factor graph a GNN document declares; pymdp works from dense
  tensors (tier T-A).

## Opponent models, rationality and metareasoning

- **Boltzmann rationality.** The reply likelihood
  `softmax(beta * value)` is Luce's (1959) choice rule. Inferring an
  opponent's type from observed choices is inverse planning in the sense of
  Baker, Saxe and Tenenbaum (2009). The M6 types are hypotheses of this kind,
  and the M11 "mirror" type models the opponent as an expected-free-energy
  agent, which is a theory of mind of depth one.
- **Human-like move prediction.** McIlroy-Young et al. (2020) show that move
  prediction differs from move quality, and that models trained to predict
  human moves can be tuned to skill levels. The M12 learning module fits
  type precisions from game records with the same likelihood the agent uses
  for inference.
- **Metareasoning (M7).** Russell and Wefald (1991) treat computation as an
  action valued by its expected improvement of the decision. Lieder and
  Griffiths (2020) cast cognition as resource-rational. M7 makes "search
  deeper" a control state whose value is information gain about which move is
  best, set against a declared compute cost.
- **Calibration.** The opponent-type posterior is scored with the Brier score
  (Brier, 1950) and expected calibration error (as popularised by Guo et al.,
  2017).

- **Opponent-model search.** Iida et al. (1993) replace the minimax
  assumption with a model of the opponent's evaluation; Carmel and
  Markovitch (1998) make the model recursive; Albrecht and Stone (2018)
  survey type-based and recursive agent modelling; Southey et al. (2005)
  keep a Bayesian posterior over opponent strategies in poker.
- **Value of computation.** Hay et al. (2012) treat which computation to run
  as a Bayesian selection problem; Callaway et al. (2022) find human planning
  broadly consistent with resource-rational strategies.
- **Information as an objective.** Lindley (1956) defines the expected
  information of an experiment; MacKay (1992) notes that such criteria assume
  a correct hypothesis space, which bounds the epistemic term against
  opponents none of the declared types match.

## Computer chess

- **Complexity.** Shannon (1950) set out the search problem and the game-tree
  estimate. Allis (1994) refined the game-tree complexity. Tromp's sampling
  estimate of (4.822 ± 0.028) × 10^44 legal positions is the number SPEC §0.1
  uses. These figures are why the full-board model cannot have a dense `B` and
  uses a rules oracle (tier T-C).
- **Search and learning engines.** Deep Blue (Campbell, Hoane and Hsu, 2002)
  and AlphaZero (Silver et al., 2018) define strength. The SPEC's non-goals
  rule out competing with them: this repository measures transparent
  generative models and makes no claim of playing strength.
- **Endgame tablebases (M2–M4).** Retrograde analysis (Thompson, 1986)
  computes exact game values backwards from mates. The endgame models solve
  KQK, KRK and KPK this way and use the tables both as verified-tier
  observations and as ground truth for the agent's policy.
- **Small variants (M0, M1).** Gardner (1962) introduced Hexapawn as a
  machine-learning teaching game (a second-player win). Gardner's 5×5
  minichess is weakly solved as a draw (Mhalla and Prost, 2013).

## Search depth, compute and ratings (C1, E12–E14)

- **Search cost.** Knuth and Moore (1975) analysed alpha-beta pruning, whose
  best case visits on the order of b^(d/2) leaves instead of b^d. The EFE
  planner here does not prune: its first two plies are exhaustive and beams cap
  the rest, so its cost per decision follows the beam recursion that C1 checks
  against measured counts.
- **Depth against strength.** Thompson (1982) played versions of Belle one ply
  apart at depths 3–8 and found about 246 rating points per ply, with no
  significant diminishing returns. Heinz (1998) measured how often deeper
  iterations change the best move and found no conclusive decline up to 14
  plies. Heinz (2001) then found diminishing returns at 95% confidence in
  Fritz 6 self-play at depths 5–12, seen as fewer wins and more draws. E13 and
  E14 ask the same question of an EFE planner at horizons 1–4 with beams, so
  only the form of the relation is comparable, not its size.
- **Ratings from paired comparisons.** Bradley and Terry (1952) give the
  model, Hunter (2004) the MM algorithm used to fit it, and Elo (1978) the
  logistic rating scale. Coulom's whole-history rating (2008) extends the
  dynamic Bradley–Terry model to players whose strength changes; the pool here
  is static, so a single fit with a stratified bootstrap (Efron and Tibshirani,
  1993) suffices. Every rating is internal to a closed pool anchored at the
  random mover.
- **Compute scaling laws.** Kaplan et al. (2020) found power laws in compute
  for language-model loss. Jones (2021) found board-game agents' Elo rising
  roughly linearly in log compute until it saturates, with training and
  test-time compute trading off. E13 and E14 fit Elo against log positions
  evaluated per move, and E14 separates depth from width at matched cost. E15
  compares linear, quadratic, saturating power-law and logistic forms by AICc
  (Hurvich and Tsai, 1989) and bootstrap selection frequency (Buckland et al.,
  1997); see [scaling.md](scaling.md).

- **Depth, pathology and expertise.** Nau (1982) shows that deeper minimax
  search can decide worse on idealised trees; Chase and Simon (1973) and
  Gobet and Simon (1996) locate much of human chess skill in pattern
  recognition; van Opheusden et al. (2023) find estimated planning depth
  rising with expertise in a board game.
- **Rating systems.** Glickman (1999) and Herbrich, Minka and Graepel (2007)
  carry rating uncertainty in the model for changing populations; the pool
  here is static, so a Bradley–Terry fit with a bootstrap suffices.

## Hidden information (M9, M10)

- **Kriegspiel.** Bolognesi and Ciancarini (2003) programmed the Kriegspiel KR
  vs K ending. Ciancarini and Favini (2009) applied Monte Carlo tree search to
  full Kriegspiel. The M9 model takes the KR vs K setting and keeps an *exact*
  Bayesian belief over the hidden king's square, so the value of an attempted
  move, including an illegal attempt, can be scored as information gain rather
  than by sampling.
- **Perception (M10).** The perceptual model needs only a different tied
  likelihood `A_sq` (a confusion matrix). Restricting inference to the
  oracle's legal replies is the structural prior that makes noisy board
  readings decodable.

## What is new here, and what is not

New: a single specification language (GNN), pinned and conformance-checked,
carries every model family from Hexapawn to full chess. Exact models are
verified against solved values (Hexapawn's second-player win, endgame
tablebases). Every move of every agent carries its EFE decomposition. Two
failure modes of KL risk in a win/draw/loss outcome space are measured and
documented, together with the declared remedy.

Not new: the rules of chess, retrograde analysis, Boltzmann opponent models,
and active inference itself, all of which are cited above. Not claimed: playing
strength against humans or engines, any external rating (the Elo figures of
E12–E14 are internal to a closed pool), or equivalence with published
sophisticated-inference implementations beyond the tested limits.
