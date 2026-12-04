# Abstract {.unnumbered}

Orthodox chess is a deterministic, perfect-information game. A player can
observe the board and still face uncertainty about an opponent's policy, or
have too little computation to evaluate the consequences of a move. We
express these problems as a family of generative models in Generalized
Notation Notation (GNN), from Hexapawn and tablebase endgames to full chess,
Kriegspiel, and noisy perception. A pinned parser checks the declarations, and
family tests link them to the code that runs them. A digest-pinned rules oracle
computes full-board transitions on demand.

The full-board agent updates a posterior over opponent types and records how
expected costs, information about the type, and search continuations contribute
to its choices. An objective ablation documents two failure modes of
Kullback–Leibler risk for the declared win/draw/loss forecast. Exact planners
recover the solved Hexapawn outcome and match tablebase-optimal mating play
under the studied endgame conditions. In the restricted Kriegspiel rook
endgame, including information gain increases the number of mates against
the seeded uniform defender.

In the closed rating pool, the second ply gained {{E13_STEP_GNN_H2_GAIN}}
internal Elo along the tested depth sequence. Later depth steps yielded smaller
estimated gains, and a policy that selectively buys deeper search achieved a
high fitted rating with fewer feature evaluations than always searching to
three plies. The depth sweep spanned {{E14_DIM_DEPTH_RANGE}} internal Elo.
In the crossed design, planning depth explained
{{E16_FIT_EPISTEMIC_DEPTH_SHARE}}% of the between-cell variance for epistemic
weight, and the interaction contrasts were inconclusive. In matched
synthetic games, the strongest epistemic weight produced its largest
true-type posterior gain at the declared types. Its fitted gain declined as
the types converged. Score contrasts remained inconclusive near the scoring
ceiling. These results characterize the declared agents, their tested
opponents, and the recorded opening schedule.

**Suggested citation.** Friedman, D. A. (2026). *Chess as Generative Models:
Active Inference Agents Specified in Generalized Notation Notation, from
Hexapawn to Full Chess* (Preprint v1). Zenodo.
<https://doi.org/10.5281/zenodo.24837996>

GitHub repository: <https://github.com/ActiveInferenceInstitute/Active_Chessference>
