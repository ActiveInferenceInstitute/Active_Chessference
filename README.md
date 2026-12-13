# Active_Chessference

Chess as Generalized Notation Notation (GNN) generative models for active
inference agents. It contains exact micro-models, a full-board
opponent-modeling agent, a perft-validated rules oracle, and moves that come
with their expected-free-energy (EFE) decomposition.
[Browse the documentation](docs/README.md).

**Preprint v1.** Read *Chess as Generative Models* as a [PDF](https://github.com/ActiveInferenceInstitute/Active_Chessference/releases/download/paper-v1/active_chessference_paper_v1.pdf)
or with the [complete HTML reader](output/web/index.html). Cite the
[version DOI](https://doi.org/10.5281/zenodo.24837996) and download the offline
reader and checksums from the [paper-v1 release](https://github.com/ActiveInferenceInstitute/Active_Chessference/releases/tag/paper-v1).

![Cover: one decision of the full-board agent, drawn as its generative model](output/figures/cover.png)

The graphical abstract, in three pages:

- [Models](output/figures/ga_models.png): chess as a family of GNN documents.
- [Agent](output/figures/ga_agent.png): how the agent decides.
- [Strength](output/figures/ga_strength.png): what planning costs and what it buys.

- Repository: `Active_Chessference` · distribution `gnn-chess` · import `gnn_chess`
- Specification: [`SPEC.md`](SPEC.md) (GNN_Chess v0.1.0-draft)
- GNN: pinned consumer of `Generalized_Notation_Notation` v6.0.0 ([pin](.github/gnn-pin.json), [pointer](.github/GNN.md))

## What is here

Fourteen packaged GNN documents, each parsed by the pinned upstream parser and
checked against the code that runs it ([inventory](docs/results.md)):

| Family | Model | Tier | Verified against |
|---|---|---|---|
| M0 | Hexapawn, exact (white, black) | T-A inline | solved game (second-player win), minimax limit |
| M1 | Gardner 5×5 minichess | T-C oracle | 8×8 differential vs the standard oracle |
| M2–M4 | KPK, KRK, KQK endgames | T-B sidecar + T-C | retrograde tablebases (mate in 10 / 16 golden maxima) |
| M5+M6 | Full board with opponent-type inference | T-C oracle | perft, python-chess differential |
| M7 | When to search deeper (metareasoning) | T-A, calibrated | recorded calibration run |
| M8 | Plans above moves (hierarchy) | T-A | plan-matches-situation tests |
| M9 | Kriegspiel KR vs K, exact belief | T-C | oracle-checked referee |
| M10 | Perception with a camera confusion matrix | T-C | every other declaration equals M5 |
| M11 | Theory of mind (mirror opponent type) | T-C | mirror weights equal the agent's |
| M12 | Learning precisions and habits from games | T-A | parameter recovery, calibration |
| — | SPEC Appendix A strategic exemplar | T-A | canonical `B` orientation |

The full-board agent picks each move by minimising

```text
G(u) = E_Q[-ln σ(C_outcome)] + E_Q[-ln σ(C_eval)] − I(opponent type ; reply | u) + E[continuation]
```

with the rules oracle as its transition model, Boltzmann reply likelihoods per
opponent type, and a Bayesian type posterior. Every move carries its
decomposition (annotated PGN, UCI `info`, dashboard). The A1 ablation in
[`docs/theory.md`](docs/theory.md) explains why the model takes this form.

**Cost, strength and model dimensions.** C1 accounts for what each model and
the planner cost, exactly and with the pinned GNN package's resource
estimator ([complexity](docs/complexity.md)). E12 rates the agents in a closed
pool on the Elo scale (Bradley–Terry, bootstrap intervals), and E13 fits
strength against search compute ([ratings](docs/ratings.md)). E14 measures how
strength moves along each generative-model dimension: planning depth and
width, sophistication (precision over future choices, anticipated belief
updates), epistemic weight and the composition of pragmatic preferences
([dimensions](docs/dimensions.md)). E16 crosses planning depth with
epistemic weight, evaluation preference and future-choice precision to ask
whether each dimension's effect depends on depth
([interactions](docs/interactions.md)). E15 compares linear, quadratic, saturating
and logistic laws of strength in log compute, with the marginal returns each
implies ([scaling](docs/scaling.md)). E17 makes the opponent types harder to
tell apart and asks whether weighting the information gain about the type then
buys faster identification or score ([probing](docs/probing.md)). Ratings are
internal to the pool, not FIDE or engine ratings.

**Interfaces.** `gnn-chess dashboard` serves a loopback web app (play, analysis,
model inspector, Hexapawn). `output/web/game_explorer.html` is a
self-contained explorer of seeded games, rebuilt by `scripts/explorer/build.py`;
`output/web/tournament_explorer.html` browses the rated games (ladder,
strength against compute, score matrix, replay), rebuilt by
`scripts/explorer/build_tournament.py`. The archived explorer and combined print edition are available from
[`large-outputs-v2`](https://github.com/ActiveInferenceInstitute/Active_Chessference/releases/tag/large-outputs-v2).
To restore those bytes and check their [digests](release-manifest.tsv), use
`scripts/fetch_release_assets.sh` from the
[recorded source revision](https://github.com/ActiveInferenceInstitute/Active_Chessference/tree/39c609577b244ab180db52b1d0e0587a5bc1c6ff).
The [locked render](docs/reproduction.md#rebuild-the-pdf-and-html) produces the
current combined PDF from the current checkout.
The [model explorer](output/web/model_explorer.html) shows every packaged GNN
document and every tensor it declares as an interactive heatmap, offline;
`scripts/explorer/build_models.py` rebuilds it and `./run.sh docs` checks it.
The [manuscript reader guide](docs/manuscript/README.md) links the PDF and HTML editions
and their evidence. See [Reproduction](docs/reproduction.md) for the locked
render workflow and [Publication](docs/publication.md) for release preparation.

## Status

Version 0.2.0. Every SPEC model family has at least a first implementation;
[`docs/roadmap.md`](docs/roadmap.md) records the scope of each and what
remains open. [`docs/results.md`](docs/results.md) records the command, commit,
and environment for each measured result. The ratings describe performance
within the registered agent pool under the stated experiment protocols.
[`docs/scholarship.md`](docs/scholarship.md) maps the prior work.

## Install and run

```bash
uv sync --locked                                   # Python 3.12–3.14, uv 0.13.x (CI: 0.13.7)
uv run --locked --no-sync gnn-chess perft --depth 4          # 197281
uv run --locked --no-sync gnn-chess hexapawn --games 200     # exact M0 agents
uv run --locked --no-sync gnn-chess analyze --fen "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
uv run --locked --no-sync gnn-chess play --white gnn --black typed:materialist --out runs/demo
uv run --locked --no-sync gnn-chess uci            # offline UCI engine for GUIs
uv run --locked --no-sync gnn-chess dashboard      # loopback web app on http://127.0.0.1:8765
uv run --locked --no-sync python scripts/run_experiments.py   # every registered experiment
```

```python
from gnn_chess.aif.agent import GNNChessAgent
from gnn_chess.oracle import Game

agent = GNNChessAgent.from_model()  # digest-checked, pinned-parser-bound
game = Game()
move = agent.select_move(game)
print(move.uci(), agent.decisions[-1].comment(agent.type_names))
```

Run `./run.sh package` after preparing the locked development environment to
build a source distribution and wheel and exercise the installed package from a
temporary directory. See [Testing](docs/testing.md).

## Gate

[`run.sh`](run.sh) runs the local review gates defined in
[`scripts/gate.py`](scripts/gate.py). The manually dispatched hosted job
`gnn conformance (pinned)` runs selected arms on Linux.

```bash
./run.sh all
./run.sh package
```

`./run.sh gnn` runs the upstream importer reader (`python -m gnn.importers check
--require-pointer`), the generated-model drift guard, and
[`scripts/validate_gnn_spec.py`](scripts/validate_gnn_spec.py). The validator
exits 0 on pass, 1 on failure and 2 when the pinned runtime is unavailable;
exit 2 is never a pass.

## License

Code and documentation are MIT ([`LICENSE`](LICENSE)). The runtime uses the
pinned upstream GNN distribution. The development group supplies python-chess
(GPL-3.0-or-later) for differential tests and optional research comparisons.
See [`docs/licensing.md`](docs/licensing.md).

## Active Inference Skills

See the [repository skill bundle](skills/README.md) for portable procedures, their source revisions, and installation instructions.
