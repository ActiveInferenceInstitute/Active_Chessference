# Architecture

## Layers

```text
            ┌───────────────────────────── interfaces ─────────────────────────────┐
            │  gnn-chess CLI (cli.py)   UCI shim + leased runner (engines/uci.py)   │
            └───────────────────────────────────┬──────────────────────────────────┘
                                                │
   play/ (match runner, baselines, typed opponents) ── viz/ (SVG boards), annotated PGN
                                                │
            aif/  agents ── planner (full board) ── exact (enumerated) ── opponent types ── efe
                                                │  binds
            gnn/  spec.py (pinned upstream parser) ── binding.py (bind + drift checks) ── emit.py
                                                │  reads              ▲ emits
            models/ (packaged *.gnn.md + manifest.json)  ◄── generate/ (deterministic generators)
                                                │
            encode/ (square factors, features, colour flip)   variants/ (Hexapawn)
                                                │
            oracle/ (board, game, notation, PGN, perft) — the single source of legality
```

Dependencies point downward only. The oracle imports nothing above it. The GNN
layer is the only consumer of the upstream `gnn` package; it uses the
parser entry point (`gnn.parsers.markdown_parser`), `gnn.parsers.basic`
validation and, in the gate, `gnn.importers`, which are the declared consumer
surfaces of the GNN composability standard. It does not reach into
`gnn.render` or `gnn.pipeline`.

## Data flow for one move

1. `GNNChessAgent.from_model()` reads `full_board_m5.gnn.md` from the package,
   checks its SHA-256 against `manifest.json`, verifies the installed parser
   against `.github/gnn-pin.json`, parses, and binds `FullBoardParams`:
   `A_sq`, `C_m69`, `C_m70`, `eval_bins`, `W_eval`, `k_eval`, `draw_band`,
   `gamma`, `beta_opp`, `W_opp`, `D_f68` and the planner hints in
   `ModelParameters`.
2. `select_move` asks the `Planner` for the EFE of every legal move: the oracle
   supplies successors, the feature module supplies evaluations, the opponent
   types supply the reply likelihood `A_m68`, and terminal positions are
   adjudicated by the oracle's rules, including claimable repetitions against
   the game history.
3. The minimum-`G` move is returned (ties by sorted UCI), and a `Decision` keeps
   the full ranked decomposition for PGN comments and UCI `info` lines.
4. After the opponent replies, `observe` applies Bayes' rule to the type
   posterior with the reply's likelihood under each type.

## SPEC-to-module map

| SPEC | Module |
|---|---|
| §4.1 square factors | `encode/square_factor.py` (`FACTOR_SIZES`, `encode`, `decode`) |
| §4.3 colour flip | `encode/features.py:flip` |
| §7 rules oracle | `oracle/board.py`, `oracle/game.py`, `oracle/notation.py`, `oracle/interface.py` |
| §7.3 GCH-ENC-002 oracle hash | `oracle/interface.py:oracle_hash`, recorded in `chess:rules_oracle_hash` |
| §10 opponent modeling | `aif/opponent.py`, `aif/agent.py:GNNChessAgent.observe` |
| §11.3 features | `encode/features.py` |
| §12 planning | `aif/planner.py` (full board), `aif/exact.py` (enumerated) |
| §13.1 UCI | `engines/uci.py` |
| §15 generators | `generate/hexapawn.py`, `generate/full_board.py`, `generate/__init__.py` |
| §16 validators | `scripts/validate_gnn_spec.py`, `gnn/binding.py:check_full_board`, tests |
| §18 evaluation | `play/match.py`, `play/agents.py`, `scripts/run_experiments.py` |
| §19 visualization | `viz/board_svg.py`, `aif/agent.py:Decision.comment` (annotated PGN) |
| §20 interfaces | `cli.py`, `engines/uci.py` |

The SPEC §25 layout is a proposal; this repository folds `plan/` and
`opponent/` into `aif/`, `interfaces/` into `cli.py` and `engines/`, and
`validate/` into `gnn/binding.py` plus the scripts, because each currently holds
one or two modules.
