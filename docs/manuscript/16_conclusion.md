# What the executable chess models establish about inference and play {#sec:conclusion}

Chess can be specified as a family of auditable generative models. The
declarations connect rule state, opponent likelihoods, preference costs,
and search decisions, and record where each implementation uses a
tablebase, an oracle, or a bounded approximation. Solved endgames and
differential checks provide implementation evidence. The move traces and
ablation provide evidence about the stated objective, including when
predicted outcome entropy and terminal preference costs lead to different
choices.

Within the fixed rating pool, the largest measured gain along the tested
depth sequence came from the second ply. Selective look-ahead and the
depth-by-width grid show how the sampled configurations trade feature
evaluations for internal rating. The sampled interaction contrasts remain
imprecise. In matched synthetic E17 games, the strongest epistemic weight
had its largest posterior gain at the declared types. The fitted decline
with type convergence and the archived forecast scores characterize what
the agent learned, alongside inconclusive score contrasts. E8 supplies
separate evidence that information can aid play when the hidden variable
is a king's square and the referee supplies informative observations.

The model catalogue, tensor figures and listings, code, and receipts
make these claims inspectable. Extending the predictive claims would
require observations from opponents outside the declared sampler family.
Extending the rating and compute claims would require a broader schedule
and a measure of search effort matched to the comparison being made.
