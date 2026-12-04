# Functional form of strength scaling (experiment E15)

E13 fits internal Elo against log compute with a straight line, and E14 adds
a quadratic term. E15 asks which functional form the measurements support,
what each form implies about the returns to more compute, and where the
evidence stops. It reads E14's receipt and E14's joint bootstrap replicates
and plays no games. The numbers are in [results.md](results.md) under E15, the
figures are listed in [figures.md](figures.md), and the rating protocol is in
[ratings.md](ratings.md).

## Data

- **Ratings.** These are E14's joint Bradley–Terry ratings, fitted over E12's
  and E14's games and anchored at the random mover (`random = 0`). With them
  come the stratified bootstrap replicates in
  `output/tournament/dimension_bootstrap.json`: games resampled within each
  pairing and refitted, aligned across players.
- **Cost.** `x = log10 N`, where `N` is positions evaluated per move: the
  measured number of calls of the feature encoder. Wall seconds per move are
  the robustness axis.
- **Configuration sets.**
  - `depth_width` is E14's pooled set: `gnn-h1`, `gnn-h2` and the horizon ×
    beam grid. Only depth and width vary, so this is the controlled compute
    sweep.
  - `all_gnn` is every searching GNN configuration (positions evaluated > 0).
    It adds the cognition agents, the ablations and the sweep points of the
    other model dimensions. Configurations at the same cost differ in settings
    that are not compute, so this set describes the pool's envelope, not a
    controlled sweep.

## Candidate laws

| Form | Law | Parameters and reading |
|---|---|---|
| linear | `E = a + b x` | `b` is Elo per decade of `N`, and `b log10 2` is Elo per doubling, the same at every cost |
| quadratic | `E = a + b x + c x^2` | `c < 0` is concave. The curve peaks at `x* = -b / 2c` and falls beyond it, so it describes the data locally, not asymptotically |
| saturating power law | `E = E_inf - G (N / N_c)^(-alpha)`, `alpha > 0` | `E_inf` is the asymptote. `G` is the gain from the cheapest configuration (`N_c`) to the asymptote, and `alpha` the rate. As `alpha → 0` with `G alpha` fixed the law becomes a line |
| logistic in `x` | `E = E_low + (E_inf - E_low) / (1 + exp(-k (x - x0)))`, `k > 0` | Both plateaus are free. `k` is the steepness per decade and `10^x0` the midpoint cost |

A saturating exponential in `x`, `E_inf - A exp(-r x)`, is not a fifth
candidate. Because `exp(-r x) = N^(-r / ln 10)`, it is the power law with
`alpha = r / ln 10`.

## Fitting

- **Weights.** Each configuration is weighted by `1 / var`, the inverse of
  its bootstrap rating variance (floored at 1 Elo²). These are the weights of
  E13 and E14, so E15's quadratic reproduces E14's pooled fit.
- **Variable projection** (Golub and Pereyra, 1973). At fixed `alpha`, the
  power law is linear in `(E_inf, G)`. At fixed `(k, x0)`, the logistic is
  linear in `(E_low, E_inf)`. Those coefficients are solved exactly by
  weighted least squares. The nonlinear parameters are found by a grid search
  refined by golden-section search (Kiefer, 1953):
  - `alpha` on a 121-point log grid over `[0.01, 5]`;
  - `k` on a 41-point log grid over `[0.25, 40]` per decade;
  - `x0` on 61 points, from half a decade below the data to half a decade
    above;
  - the logistic's two parameters are refined by three rounds of
    alternating golden-section search.

  The implementation is `gnn_chess.rating.forms` and uses NumPy only.
- **Bounds.** A fit that ends on a search bound is flagged. `alpha` at its
  lower bound means no curvature can be detected, so the law is a line. `k` at
  its upper bound means a step. Each form reports the share of bootstrap
  replicates whose fit ends on a bound.

## Statistics

- **Noise model.** Each rating is Gaussian about the law, with its bootstrap
  variance taken as known and independent of the others. Then
  `-2 log L = chi2 + sum log(2 pi var)`. The sum is the same for every form on
  the same data, so the small-sample criterion is
  `AICc = chi2 + 2k + 2k(k+1) / (n - k - 1)` (Akaike, 1974; Hurvich and Tsai,
  1989), with `k` the parameters of the mean. No variance parameter is
  counted, because the variances are not fitted. The Akaike weights
  `exp(-Δ / 2)`, normalised over the forms, compare the forms on these data
  (Burnham and Anderson, 2002).
- **Adequacy.** `χ²/dof` near 1 means the bootstrap variances account for the
  scatter about the law. A value well above 1 would mean that configurations
  differ by more than compute and noise explain.
- **Correlated ratings.** Ratings fitted jointly share games and anchors, so
  their bootstrap replicates are correlated, and E15 reports the mean pairwise
  correlation. The comparison is repeated with the full bootstrap covariance
  in place of the diagonal (generalised least squares). The results report
  this as "weight, full covariance".
- **Bootstrap.** Every form is refitted on every replicate with the same
  weights. Parameter and derived-quantity intervals are the 2.5 and 97.5
  percentiles. The selection frequency is the share of replicates in which a
  form has the lowest AICc (Buckland et al., 1997).
- **Leave-one-out.** Each configuration is left out in turn, the law is
  refitted on the rest, and the left-out rating is predicted.
  - Interior points are pooled as a weighted RMSE, and the worst interior
    point is named.
  - The cheapest and costliest configurations are listed separately, because
    leaving one of them out turns prediction into extrapolation. `gnn-h1`
    lies far below every other configuration in cost.
  - If the refit without an end point lands on a search bound, its prediction
    is set by the bound, not the data, and is reported as unidentified.
- **Derived quantities.**
  - **Marginal Elo per doubling.** This is `dE/dx · log10 2` at the depth
    family's measured costs. By form it is `b log10 2` (linear),
    `(b + 2 c x) log10 2` (quadratic), `G alpha ln 2 (N / N_c)^(-alpha)`
    (power law) and `(E_inf - E_low) k s (1 - s) log10 2` with `s` the
    sigmoid (logistic).
  - **Observed steps.** E14's adjacent depth steps are divided by the
    doublings of cost, as is their paired bootstrap interval. Beside them sits
    each law's average slope over the same step. As in E14, a step whose cost
    changes by less than √2 is not expressed per doubling.
  - **Quadratic peak.** `N* = 10^(-b / 2c)`, with `P(c < 0)` and the
    probability that the peak lies inside the observed costs.
  - **Saturation.** For each saturating form, this is the gain from the
    cheapest configuration to the asymptote and the cost at which 90% of
    that gain is reached. For the power law that cost is `N_c 10^(1 / alpha)`;
    for the logistic it is solved in closed form. The share of the gain that
    the costliest configuration realises is reported too. The 90% point is
    flagged as an extrapolation when it lies beyond the costliest
    configuration, together with the share of replicates that put it there.
    The best saturating form is whichever of the two has the larger Akaike
    weight.
- **Wall time.** The same analysis is repeated against seconds per move.
  Wall time depends on the machine and its load during the tournament (four
  worker processes); positions evaluated do not.

## How to read the results

- Akaike weights are relative. They rank these four forms on these points
  under the stated noise model, and a form can lead and still fit badly.
  Read `χ²/dof` for absolute fit.
- When the Akaike weights and the selection frequencies agree, the ranking
  survives resampling. When they disagree, the data do not separate the forms.
- Forms that fit the observed points about equally well can disagree outside
  them. The quadratic turns down, the power law levels off and the line keeps
  rising. Where the curves part, in the shaded parts of `scaling_forms`, the
  data do not decide.
- Marginal returns per doubling are the practical quantity: what the next
  doubling of search buys at a given cost. The observed depth steps in
  `marginal_returns` are the model-free check on them.
- The 90% point and the asymptote are properties of a fitted law, not
  measurements. Read them with their intervals and the extrapolation flag.

## Figures

| Name | Shows |
|---|---|
| `scaling_forms` | each law with its bootstrap band, one panel per form and configuration set, the other laws in grey, the 90% point of each saturating law, and costs beyond the observed range shaded |
| `marginal_returns` | Elo per doubling against cost for the laws with Akaike weight ≥ 0.1 in a set, with bands, beside E14's observed depth steps |
| `scaling_selection` | per form and set: the Akaike weight, the full-covariance weight and the bootstrap selection frequency |

## Receipt layout

E15's entry in `output/results.json` holds one block per cost axis
(`evaluations`, `seconds`) and configuration set (`depth_width`, `all_gnn`).
Under, for example, `/experiments/E15/result/evaluations/depth_width`:

- `best`, `best_weight`, `most_selected`, `most_selected_fraction` and
  `best_saturating`;
- `forms/<form>/` with `akaike_weight`, `akaike_weight_full_covariance`,
  `selected_fraction`, `chi2`, `chi2_per_dof`, `delta_aicc`, `parameters`,
  `intervals`, `at_bound_fraction`, `loo` and
  `per_doubling/<player>/{value, interval}`;
- `forms/quadratic/peak` and `forms/<power|logistic>/saturation`, with
  `cost`, `cost_interval`, `beyond_observed`, `p_beyond_observed`,
  `gain_to_asymptote` and `realised_at_costliest`;
- `steps`: E14's depth steps per doubling, with each law's secant.

## Limitations

- **Few points.** The controlled set has nine configurations, and the laws
  have two to four parameters, so few residual degrees of freedom remain and
  AICc's small-sample correction is large. The four-parameter logistic pays
  the most for it.
- **A gap in cost.** No configuration lies between `gnn-h1` and `gnn-h2` in
  cost, because both of their plies are searched exhaustively. The shape of
  the rise between them is not observed. The logistic places its whole
  transition in that gap, and much of the power law's curvature rests on the
  single point `gnn-h1`, which the leave-one-out ends make visible. A planner
  that narrows the first reply node would fill the gap.
- **Correlated ratings.** The diagonal likelihood ignores the correlation
  between ratings that share games and anchors. The full-covariance weights
  check it; the bootstrap intervals carry it, because each replicate is a
  joint refit.
- **Internal pool.** Elo here is internal to a closed pool anchored at the
  random mover. The asymptote `E_inf` is a level within this pool and would
  move with the pool. It is not a ceiling on chess strength.
- **One planner.** `N` counts positions evaluated by this planner with its
  declared features. The laws describe this model's returns to its own search
  and do not transfer to other search algorithms.
- **Extrapolation.** Asymptotes, 90% points beyond the costliest
  configuration, and any curve in the shaded parts of the figures are
  extrapolations.
- **Four hand-picked forms.** Other shapes, such as a broken line, are not
  compared. A selection frequency is not the probability that a form is
  true.
- **Deterministic pairings.** As in E12, GNN-against-GNN games are one fixed
  game per opening and colour, so intervals describe variation over the
  opening suite, not over repeated play.

## Reproduce

```bash
uv run --locked --no-sync python scripts/run_experiments.py --only E15   # after E14
uv run --locked --no-sync python scripts/make_figures.py --only scaling_forms,marginal_returns,scaling_selection
```

E15 takes seconds: it refits recorded ratings and replays no games. `--quick`
uses the first 100 bootstrap replicates.

## References

- Akaike, H. (1974). A new look at the statistical model identification.
  *IEEE Transactions on Automatic Control* 19(6), 716–723.
- Buckland, S. T., Burnham, K. P. and Augustin, N. H. (1997). Model
  selection: an integral part of inference. *Biometrics* 53(2), 603–618.
- Burnham, K. P. and Anderson, D. R. (2002). *Model Selection and Multimodel
  Inference: A Practical Information-Theoretic Approach*, 2nd ed. Springer.
- Efron, B. and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*.
  Chapman & Hall.
- Golub, G. H. and Pereyra, V. (1973). The differentiation of pseudo-inverses
  and nonlinear least squares problems whose variables separate. *SIAM
  Journal on Numerical Analysis* 10(2), 413–432.
- Hurvich, C. M. and Tsai, C.-L. (1989). Regression and time series model
  selection in small samples. *Biometrika* 76(2), 297–307.
- Jones, A. L. (2021). Scaling scaling laws with board games.
  arXiv:2104.03113.
- Kaplan, J. et al. (2020). Scaling laws for neural language models.
  arXiv:2001.08361.
- Kiefer, J. (1953). Sequential minimax search for a maximum. *Proceedings of
  the American Mathematical Society* 4(3), 502–506.
