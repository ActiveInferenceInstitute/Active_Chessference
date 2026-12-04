# What the recorded comparisons support and leave open {#sec:discussion}

## What GNN conformance establishes {#sec:disc-conformance}

A passing check identifies a well-formed declaration under the pinned
parser and tests specified correspondences with its implementation.
Enumeration, differential validation, and model fit ask different
questions. Hexapawn and the tablebases provide solved reference values.
The full-board differential runs test rules and notation on sampled
positions. Predictive fit depends on the likelihoods assigned to real
observations. Here the full-board types, their precisions, and most
preference scales are authored assumptions. The synthetic learning study
and the calibrated M7 likelihood illustrate which parameters can be
estimated and what separate evidence that requires.

## Uncertainty in a fully observed game {#sec:disc-uncertainty}

The identity observation channel reveals the current board. Predictions
about future boards still depend on which replies an opponent may choose.
The agent uses the posterior over a stationary opponent type to represent
one source of that uncertainty. Its heuristic outcome forecast and
bounded search also have finite evaluative resolution. The noisy-reading
and Kriegspiel models move uncertainty into the current board itself, by
changing the observation likelihood or introducing an explicitly hidden
piece. This makes it possible to study information about a current state
and information about a policy within a shared modelling language.

## How the objective changes costs and information gain {#sec:disc-objective}

The ablation in @sec:fullboard-objective documents two behaviours of the
chosen win/draw/loss forecast and preferences. Soft outcome preferences
can make a higher-entropy forecast cheaper under KL, and sharp forecasts
can make the objective insensitive to meaningful position differences.
The executable agent instead uses expected outcome and evaluation
preference costs with a separate term for information about the type.
The choice is supported here by explicit ablations of those models.

Common control-as-inference formulations use a trajectory or action entropy
term [@levine2018reinforcement]. The entropy at issue in this ablation is
over predicted outcomes. The expected, generalised, and constrained Bethe
free energies also differ in where preferences and information terms are
introduced [@parr2019generalised; @vandelaar2022active]. The identity in
@eq:modal-risk-identity states the matched-channel identity behind one standard interpretation.
The square channel and WDL forecast are separate diagnostics in this agent,
which is why the paper treats their combination as a modelling choice.

## Relation to planning as inference and opponent modelling {#sec:disc-related}

The full-board agent combines pieces that already exist separately:
planning as inference [@botvinick2012planning; @kappen2012optimal],
tree-bounded sophisticated inference [@fountas2020deep;
@champion2022branching], opponent-model search [@iida1993potential;
@carmel1998pruning] and Bayesian inference over opponent types
[@southey2005bayes; @albrecht2018autonomous]. What is new is the
specification and its testable link to implementations. The expected scores,
type forecasts, and search traces then provide separate ways to check what a
change to a declared component does.

## Planning and information in the recorded comparisons {#sec:disc-strength}

The second ply produced the largest estimated gain along the tested depth
sequence. Later comparisons also vary beam width, which matters because a
configuration can search one more ply while narrowing the set of moves and
replies that reach that ply. The equal-width grid helps separate those
choices (@sec:ratings-width). Selective look-ahead attained a high fitted
rating for relatively few feature calls in the studied pool. The observed
curve across tested configurations is consistent with diminishing returns
over this cost range. It leaves the long-run shape open.

The future-choice precision comparisons permit effects in either direction
at the tested horizons. The crossed E16 design detects no interaction
among the reported contrasts, and the intervals admit practically
meaningful changes. The matched games in @sec:probing-distinguishability
answer a separate question. In matched E17 games the strongest weight improved the posterior at
the declared types, and its fitted posterior gain declined with
convergence. The archived Brier and log-loss contrasts provide a second
description of forecast performance. Stable identification and game
score remain distinct outcomes, and their contrasts are inconclusive.
The study in @sec:hidden reports a different case in which information
about a hidden current state improves progress toward mate under a
deterministic referee.

Two literatures frame the result. In game search, more depth is not
automatically better [@nau1982investigation], and the value of a ply
depends on the evaluation it extends. Here that evaluation is a handful of
declared features, so look-ahead is the agent's only way to see
consequences the features do not encode. In human chess, strength rests
more on recognising patterns than on looking further ahead
[@chase1973perception; @gobet1996roles], although estimated planning depth
does grow with expertise in other board games [@vanopheusden2023expertise].
How the strength of an agent with a learned evaluation would depend on
depth is a question this pool cannot answer. The epistemic result has a
similar boundary. A posterior can concentrate within a misspecified
family [@berk1966limiting]. Adaptive play also governs which situations
generate replies, so the learned type is conditional on the evidence the
agent sees and on the likelihoods it can represent. The E17 comparison
directly studies matched types. Transfer of calibrated beliefs to
unmodelled opponents remains an empirical question.

## Limits of each scientific claim {#sec:disc-limitations}

- **Rules and portability.** Differential play covers sampled orthodox
  positions. The cheaper reply-leaf mate test can miss stalemate.
  Gardner exercises reuse of the recursion under separately specified
  rules. Chess960 castling and several variants remain outside this
  implementation.
- **Forecasts and identification.** E10 uses synthetic data and has
  observed undercoverage in precision recovery. E17 models the same
  likelihood family in its agent and sampler, limits the true types to
  the typed subset, and measures convergence along a single weight
  shrinkage axis. Camera errors in E9 follow a synthetic square channel.
- **Rating and compute.** The pool uses simple baselines, fixed openings,
  selected anchors, and material adjudication. Its fitted order and
  intervals concern those conditions. Feature calls count one part of
  search effort. Measured time includes implementation and hardware
  effects, and the cost models describe the sampled regime.
- **Reproduction.** Source gates and locked render receipts record the
  checks on the submitted configuration. Reusing the archived games
  preserves the observed outcomes and exposes the dependence of
  exploratory analyses on the retained sample.
