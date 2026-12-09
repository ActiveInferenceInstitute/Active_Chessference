# GNN_Chess: Full Technical Specification

> Repository note: this specification is implemented in `Active_Chessference`
> (distribution `gnn-chess`, import `gnn_chess`). Its text is reproduced from the
> owner's draft. Two formulas that lost their typesetting in transfer (§10.2 and
> §12.4) are restored in plain notation, and the two diagrams that did not
> survive (§3.1 and §5.1) are marked as omitted. Implementation status per
> section is tracked in [`docs/roadmap.md`](docs/roadmap.md). Where the
> implementation departs from this draft, [`docs/theory.md`](docs/theory.md)
> records the measured reason. [Section 24](#24-licensing-and-legal) reflects
> the licenses of the current implementation and its pinned dependencies.

Version: 0.1.0-draft
Date: 2026-12-01
Owner: Daniel Ari Friedman (Active Inference Institute; Cognitive Security)
Project name / repository: GNN_Chess
Purpose: A complete specification for expressing chess, from toy endgames to full chess, as Generalized Notation Notation (GNN) generative models for Active Inference agents, with generators, validators, engine/data bridges, planners, evaluation and publication outputs.
Related: GNN (v5.1.0), GNN-Connector (spec), GNN-BPL (spec).

## 0. Provenance, confidence and conventions

### 0.1 What is verified

GNN facts (read from the repository this session, v5.1.0): categorical POMDP contract A/B/C/D[/E]; canonical B orientation (next_state, previous_state, action) with an explicit `b_tensor_order: action_next_state_previous_state` parameter in exemplars; continuous linear-Gaussian contract F/H/Q/R; model-kind dispatch (flat, factored, hierarchical, multi-agent, learning); the unsupported/unavailable outcome distinction; the 25-step pipeline; backends (PyMDP, ActiveInference.jl, JAX, RxInfer.jl, PyTorch, NumPyro, Stan, DisCoPy, bnlearn, ngc-learn, experimental cpomdp and THRML); exemplar file structure (GNNSection, GNNVersionAndFlags, ModelName, ModelAnnotation, StateSpaceBlock, Connections, InitialParameterization, Equations, Time, ActInfOntologyAnnotation, ModelParameters, Footer, Signature).

Chess facts (search results this session): python-chess provides move generation and validation, FEN/extended FEN/Shredder FEN, SAN and UCI parsing/generation, PGN read/write with headers, comments, NAGs and variation trees, UCI/XBoard engine communication, and Chess960 support [python-chess docs]. Legal-position estimate (Tromp and Osterlund): about 4.822 x 10^44 with 95% confidence interval +/- 0.028 x 10^44. Shannon's game-tree lower bound is about 10^120 (average of ~10^3 move pairs, ~40 move pairs per game); Allis estimated at least 10^123 using branching factor 35 and 80 plies. Shannon's original position estimate was about 10^43 to 3.7 x 10^34 depending on formulation, and is not the same as the Shannon number [Wikipedia, chess complexity pages].

Computed here: raw one-hot encoding of 64 squares with 13 values each is 13^64, about 10^71.3, so a naive flat state space exceeds legal positions (~10^44.7) by roughly 26 orders of magnitude. Raw KRK-style placements (three distinct squares) are 64 x 63 x 62 = 249,984 per side-to-move, 499,968 with side to move, before legality and symmetry reduction.

Not verified in the drafting session (general knowledge): licenses of Stockfish and other optional engines, Lichess open database terms, Syzygy tablebase sizes, UCI option names such as UCI_Elo, AlphaZero action-plane counts, the "sophisticated inference" literature, Kriegspiel rules details, Hexapawn and minichess variant specifics, and perft reference values (the standard start-position perft counts 20, 400, 8,902, 197,281 for depths 1-4 are well-known but should be re-validated by tests).

Proposed (design, not existing): all sections, tags, module names, tolerances and metrics below; the ChessBinding, TransitionOracle, LegalityMask and PlannerHints GNN sections; any GNN extensions marked [GNN-EXT].

### 0.2 Normative language

MUST/SHOULD/MAY per RFC 2119. Requirement IDs: GCH-<area>-<nnn> with areas SCOPE, ENC, MOD, OBS, ACT, PREF, OPP, HIER, PLAN, ENG, DATA, VAR, GEN, VAL, EVAL, VIZ, IFC, TST, SAF, LIC, REL.

### 0.3 Headline design insight

Chess is fully observable, deterministic and two-player. As a single-agent problem it is a deterministic MDP against an adversary; it only becomes a genuine POMDP when something is hidden or uncertain: the opponent's type/policy, perception noise (camera, OCR, robot), hidden information variants (Kriegspiel, fog of war), uncertain evaluation (value function error), or the agent's own reliability. GNN_Chess therefore models chess as a family of generative models with explicit, named sources of uncertainty rather than pretending the board is hidden.

## 1. Goals, non-goals, success criteria

### 1.1 Goals

Provide model families M0-M12 (Section 5) covering tractable exact models, factored full-chess models, hierarchical strategic/tactical models, opponent-modeling POMDPs, Kriegspiel, embodied perception, multi-agent self-play and learning.

Provide generators that emit valid GNN Markdown plus sidecar tensors from a rules oracle, with hashes and reproducible seeds.

Provide validators that prove a generated model is chess-correct (perft, legality, FEN/PGN round-trips, tablebase agreement on small endgames).

Provide planning methods that respect GNN's admission contracts and scale beyond naive policy enumeration (candidate policy generators, beam search, sophisticated-inference style tree search, engine-assisted value).

Provide bridges: FEN, PGN, UCI, SAN, Chess960, UCI engines, tablebases, opening books, Lichess-style game APIs and data, ROS/camera for embodied play (via GNN-Connector).

Provide evaluation: strength, calibration, opponent-model accuracy, interpretability, and EFE decomposition per move; reproducible reports.

Provide visualization and publication outputs (board heatmaps, belief maps, PGN with belief annotations, Mermaid/graphs, manuscripts).

### 1.2 Non-goals

Beating top engines. GNN_Chess is a scientific modeling platform: transparent generative models, not a competitive engine. Strength is measured, not promised.

Replacing GNN's parser, validation or backends.

Implementing a new chess rules engine from scratch. A vetted rules oracle is used (Section 7), with perft validation.

Using unlicensed proprietary data or engine networks.

### 1.3 Success criteria (initial)

| Criterion | Target (to be measured, not assumed) |
|---|---|
| Legality | 0 illegal moves emitted by any agent over 1M plies in test suites |
| Rules correctness | Perft counts match reference at depths tested; FEN/PGN round-trip 100% on corpus |
| Exact micro-models | M2-M4 policies match tablebase-optimal result class on 100% of enumerated positions |
| Opponent inference | Posterior over opponent type calibrated (ECE reported) on synthetic and real-game data |
| Reproducibility | Same seed and hashes reproduce identical games and attestations |
| Interpretability | Every move accompanied by EFE decomposition (pragmatic, epistemic, ambiguity) and top-k alternatives |

## 2. Why chess is hard for GNN and how the spec responds

| Challenge | Number / fact | GNN_Chess response |
|---|---|---|
| State space | ~4.8 x 10^44 legal positions; 13^64 raw one-hot ~10^71 | Factorized square factors + structured transition oracle; exact enumeration only for small endgames/variants |
| Action space | Average branching ~35; game tree >= 10^120-10^123; max legal moves in a position is 218 (general knowledge) | Legality mask; candidate policy generators; hierarchical macro-actions; engine-assisted pruning |
| Dense tensors | Dense B over all positions is impossible | [GNN-EXT] transition oracle and sidecar tensors; per-square local operators; sparse formats |
| Policy enumeration | Policies = move sequences, exponential in horizon | Beam/MCTS-like policy generators; bounded horizon; value bootstrapping |
| Perfect information | No intrinsic hidden state | Opponent type, perception noise, value uncertainty, Kriegspiel as explicit hidden factors |
| Preferences | Only terminal outcomes are intrinsic | Layered preferences: terminal outcome, engine-evaluation prior, strategic heuristics, style preferences |
| Draw rules | Repetition, 50-move rule, insufficient material | Include counters/flags as state factors or oracle-enforced rules |

## 3. System architecture

### 3.1 Layered view

(Diagram omitted: it did not survive transfer. See [`docs/architecture.md`](docs/architecture.md) for the implemented layers.)

### 3.2 Components

| Component | Responsibility |
|---|---|
| Rules oracle | Single source of truth for legality, move generation, game termination; wraps a vetted chess library behind an interface; perft-tested |
| Encoders | Position to factors/tensors; FEN/PGN/UCI/SAN handling; symmetry canonicalization |
| Model generators | Emit GNN Markdown models (M0-M12) plus sidecars and hashes |
| Validators | Chess-specific checks beyond GNN's type checker |
| Planners | Candidate policy generation, beam/tree search, EFE evaluation, action selection |
| Opponent models | Hidden-type inference, Boltzmann-rational move likelihoods, style fingerprints |
| Learning | Fit opponent/habit/preferences from PGN corpora; calibration |
| Evaluation harness | Matches, tablebase tests, calibration metrics, regret metrics |
| Visualization | Board SVGs, belief heatmaps, EFE bar charts, PGN annotations |
| Interfaces | CLI, Python API, MCP, GUI, UCI-compatible shim (optional) |

### 3.3 Isolation

Engines and any non-Python tools run as leased subprocesses with CPU/time/memory limits; the GNN parent process does not import engine runtimes (follows GNN's pattern for experimental backends).

## 4. Position encoding and symmetry

### 4.1 Square-factor encoding (primary)

64 categorical factors sq_a1 ... sq_h8, each with 13 values: empty, wP, wN, wB, wR, wQ, wK, bP, bN, bB, bR, bQ, bK.

Auxiliary factors:

| Factor | Domain | Notes |
|---|---|---|
| turn | {white, black} | Side to move |
| castle_wK, castle_wQ, castle_bK, castle_bQ | {0,1} | Rights; Chess960 requires rook-file variants |
| ep_file | {none, a..h} | Only when capture is legal under chosen convention (FEN vs X-FEN vs legal) |
| halfmove_clock | bins 0..100 (or exact) | 50-move rule; binned for abstraction models |
| repetition_count | {0,1,2} | Threefold repetition; requires history; see 4.4 |
| result | {ongoing, white_win, black_win, draw} | Terminal absorbing |

### 4.2 Alternative encodings

Piece-centric: per piece (up to 32 identities) location factor of 65 values (64 squares + captured). Compact for endgames (few pieces), natural for KRK/KPK/KQK.

Bitboard-plane: 12 planes x 64 bits (AlphaZero-style input representation, general knowledge); useful for neural evaluators and sidecar export.

Abstract features: material difference bin, king safety bin, pawn structure bin, phase bin, mobility bin, tempo; used by hierarchical/strategic models (M8).

### 4.3 Symmetry canonicalization

Colour flip + board mirror (swap sides and flip ranks) maps white-to-move to black-to-move equivalents.

Left-right mirror (files a-h reversed) valid only when castling rights absent or mapped accordingly.

Generators MUST record the canonicalization applied and keep a bijection to original positions for reporting.

GCH-ENC-010 Canonicalization MUST be deterministic and idempotent; tests cover all enumerated micro-model positions.

### 4.4 History, repetition and rule counters

Because repetition depends on history, exact models either (a) include a bounded move-history factor (feasible only for micro-models), (b) delegate repetition/fifty-move adjudication to the rules oracle and treat resulting draws as terminal transitions in B (structured), or (c) abstract: repetition_risk bin in strategic models. The chosen option MUST be declared in ChessBinding.

### 4.5 Move encoding

UCI strings (e2e4, e7e8q) as canonical external ids; SAN for human output; LAN optional.

Index mapping: from(64) x to(64) x promo(5) factorization (control factors u_from, u_to, u_promo) or a flat move-index over the legal move list (variable per position; not a fixed action space).

GCH-ACT-001 Action encoding MUST be declared; flat dynamic legal-move indexing MUST be accompanied by a deterministic ordering (e.g., sorted UCI) recorded in the artifact.

## 5. Model families (M0 - M12)

Each family lists: scope, state/action/observation design, GNN model kind, tractability, backends, deliverables.

### M0: Hexapawn and 3x3 toys

Scope: Tiny pawn-only games used for end-to-end testing of generators and planners (variant specifics from general knowledge).
Design: Exhaustive enumeration of reachable states; observations equal state (or noisy variant); actions = legal moves.
Kind: discrete flat; fully enumerated A/B/C/D/E.
Backends: PyMDP, JAX, ActiveInference.jl, RxInfer.jl.
Use: CI exemplar; solved game-theoretic values used as ground truth.

### M1: Minichess variants (4x4, 5x5, 6x6)

Scope: Reduced boards (e.g., Silverman 4x4, Gardner 5x5, Los Alamos 6x6; variant definitions from general knowledge).
Design: Square-factor encoding on smaller boards; oracle-defined transitions; exact enumeration only for the smallest.
Kind: discrete factored; structured transitions.
Use: Research on planning scalability and abstraction quality before full chess.

### M2: KPK (king + pawn vs king)

Scope: Classical endgame with known theory; exact tablebase values available.
Design: Piece-centric encoding; enumerate legal positions; symmetry-reduced; absorbing outcomes {win, draw}.
Kind: discrete flat (tensorizable at reduced size); alternative: sparse sidecar.
Evaluation: Policy must achieve tablebase result class on all enumerated states.

### M3: KRK (king + rook vs king)

Scope: Basic mate; raw placement count 249,984 per side (computed above) before legality/symmetry reduction.
Design: Piece-centric; actions = legal moves of the stronger side (and a scripted/uniform defender or a second agent); preferences: mate in minimum moves via C over outcome + step cost.
Kind: discrete factored or flat sparse; [GNN-EXT] sidecar tensors recommended.
Evaluation: Optimal DTM (depth to mate) regret from tablebase, if available.

### M4: KQK, KBNK, KBBK, KNNK and other <=5-piece endgames

Scope: Progressive endgame library; Syzygy tablebase integration (general knowledge) as exact oracle.
Design: As M3 with piece-centric encodings; abstractions for 5-piece endgames using symmetric reduction and sidecars.

### M5: Full-board square-factor model, fully observed (the "Chess-MDP as POMDP")

Scope: Full chess legal move dynamics via transition oracle; observation modality identity per square (no noise) or channel noise optional.
Design: 64+ factors; actions through factored control (u_from,u_to,u_promo) or dynamic legal-move index; LegalityMask as hard prior on E (habit) with zero mass on illegal actions.
Kind: discrete factored with structured transition [GNN-EXT]; planning by candidate generation.
Backends: custom planner plugin plus a belief-propagation backend for per-square factor beliefs (when noise present).

### M6: Opponent-modeling POMDP

Hidden factors: opp_type (e.g., engine level bins, style archetypes: aggressive, positional, tactical, endgame-weak), opp_temperature (rationality precision), optional opp_opening_repertoire.
Observation: opponent's move in context; likelihood P(move | position, type) softmax over engine/evaluator scores scaled by temperature (Boltzmann rationality).
Epistemic value: probing moves that discriminate between types (e.g., offering a tactical shot to test tactical competence).
Kind: hierarchical/learning discrete with factor opp_type multiplying likelihood tensors.

### M7: Evaluation-uncertainty model

Hidden factor: true_value bin (win-prob bins) per position abstraction.
Observation: engine evaluation bin(s) at various depths, tablebase hits, static heuristics; each with trust tier and noise structure.
Use: Agent knows when to "think more" (query deeper engine) by EFE epistemic value; models resource-bounded rationality.

### M8: Hierarchical strategic/tactical model

Level 3 (strategy): plan bins (open center, attack kingside, trade down, convert endgame, fortress, etc.).
Level 2 (phase/structure): phase (opening/middlegame/endgame), pawn structure archetype, king safety, material imbalance, initiative.
Level 1 (tactics): concrete position and move candidates (M5).
Interfaces: higher levels set priors on lower-level preferences C and habits E; lower levels return evidence (eval bins, tactical themes found) upward.
Kind: hierarchical (GNN contract), 3+ levels; temporally nested.

### M9: Kriegspiel (hidden-information chess)

Scope: Players do not see opponent pieces; referee announces illegal-move attempts, captures, checks (rules from general knowledge).
Design: Belief over opponent piece configuration (factorized or particle); observations: referee messages; actions: attempted moves including illegal attempts (information-gathering).
Kind: true POMDP; tractability via factorized or particle beliefs; likely requires approximate backends.
Note: A natural showcase for epistemic value (probing moves).

### M10: Embodied/perceptual chess

Hidden: true board; robot arm state; occlusion; lighting.
Observation: per-square classifier outputs (confidence), piece-misclassification matrices (A with confusion), move-detection events; actuator success observations.
Bridges: camera and ROS via GNN-Connector (ros2.node), board sensors; trust tiers from sensor calibration.
Reference point: public work has built camera-board + robot-arm chess systems driven by foundation models, with engine fallback for guaranteed valid moves [AWS blog]; GNN_Chess would differ by using an explicit generative model and legality oracle.

### M11: Multi-agent self-play and ensembles

Two coupled agents (white, black) each with generative models of the other; theory-of-mind depth parameter k (k=0 treats opponent as environment; k=1 models opponent's model).
Ensembles: committees with different priors/temperatures; mixture-of-experts over strategic plans.
Constraints: respects backends' coupling admission.

### M12: Learning-from-games model

Learn: opponent policy parameters, habit E from PGN corpora (human style), preference parameters C from outcomes, likelihood A calibration for evaluator observations.
Methods: Dirichlet updating where GNN learning contract admits; otherwise offline fitting with sidecar export and new model hash.

### 5.1 Family dependency graph

(Diagram omitted: it did not survive transfer.)

## 6. GNN representation conventions

### 6.1 Tiers of representation (admission-aware)

| Tier | Description | Use | GNN status |
|---|---|---|---|
| T-A Inline | Tensors fully inline in Markdown | M0, small M2 | Supported by current contract |
| T-B Sidecar | Tensors in hashed sidecar files (Arrow/Parquet/HDF5/NPY) referenced from GNN | M2-M4 | [GNN-EXT] (proposal: TensorRef in InitialParameterization) |
| T-C Oracle | Structured transition/likelihood computed by a declared oracle with hash and contract | M5-M12 | [GNN-EXT] (TransitionOracle) |
| T-D Particle/approx | Belief represented by particles or factored marginals | M9, M10 | Backend-specific; may be unsupported today |

GCH-MOD-001 Every generated model MUST declare its representation tier and MUST fall back to unsupported (never silently truncate) when a backend lacks the tier.

### 6.2 Proposed GNN sections

```markdown
## ChessBinding
- variant: "standard"                   # standard | chess960 | minichess_4x4 | kriegspiel | ...
- encoding: "square_factor"             # square_factor | piece_centric | abstract
- rules_oracle: {name: "<oracle>", version: "<pin>", hash: "sha256:..."}
- history_policy: "oracle_adjudicated"  # explicit | oracle_adjudicated | abstracted
- action_encoding: "from_to_promo"      # from_to_promo | legal_list_sorted_uci
- symmetry: "colour_flip"
- fen_start: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

## TransitionOracle                       # [GNN-EXT]
- kind: "deterministic_rules"
- input: [board_factors, turn, rights, ep, counters, action]
- output: [board_factors', turn', rights', ep', counters', result]
- contract: {pure: true, total_on_legal: true, illegal_action: "refuse"}
- validation: {perft: [20, 400, 8902, 197281], fen_roundtrip: true}

## LegalityMask                           # [GNN-EXT]
- mode: "hard_prior"                      # applies zero mass to illegal actions in E and policy posterior

## PlannerHints
- candidate_generator: "engine_topk"      # uniform_legal | engine_topk | policy_net | tablebase
- k: 8
- horizon_plies: 4
- value_bootstrap: "evaluator_bin"
- search: "beam"                          # beam | mcts_like | sophisticated_inference
```

These sections are proposals; the GNN parser's handling of unknown sections MUST be verified before relying on pass-through behavior.

### 6.3 Tensor orientation

All categorical B tensors MUST follow GNN's declared orientation and include b_tensor_order in ModelParameters (as in the exemplar: action_next_state_previous_state). Column-stochastic conventions per action slice MUST be validated; no probability-mass repair is allowed (mirrors GNN's strictness).

### 6.4 Ontology annotations

Annotate variables with ActInf ontology terms (LikelihoodMatrix, TransitionMatrix, LogPreferenceVector, PriorOverHiddenStates, Habit, ExpectedFreeEnergy, HiddenState, Observation, PolicyVector, Action) plus chess terms (proposed local vocabulary: ChessSquare, ChessPiece, SideToMove, CastlingRight, EnPassantFile, OpponentType, EvaluationBin, PlanBin).

## 7. Rules oracle

### 7.1 Interface

```python
class RulesOracle(Protocol):
    name: str; version: str
    def start(self, variant: str, fen: str | None = None) -> Position: ...
    def legal_moves(self, pos: Position) -> list[Move]: ...      # deterministic order: sorted UCI
    def push(self, pos: Position, mv: Move) -> Position: ...
    def result(self, pos: Position, claim_draws: bool = False) -> Result: ...
    def fen(self, pos: Position, *, ep: str = "legal") -> str: ...
    def to_san(self, pos: Position, mv: Move) -> str: ...
    def parse_uci(self, pos: Position, s: str) -> Move: ...
    def perft(self, pos: Position, depth: int) -> int: ...
```

### 7.2 Candidate implementations

| Oracle | Notes |
|---|---|
| python-chess adapter | Move generation/validation, FEN/X-FEN/Shredder FEN, SAN/UCI, PGN, UCI/XBoard engine communication, Chess960 [python-chess docs]. The locked package is GPL-3.0-or-later and is a development dependency. |
| Engine-independent Rust/C++ move generator via subprocess | Performance for perft and large simulations; license varies |
| Own minimal oracle for micro-variants | Needed for non-standard minichess/hexapawn; MUST be perft-tested against a reference |

### 7.3 Requirements

GCH-ENC-001 The oracle MUST be deterministic; legal move lists MUST be returned in a canonical order.

GCH-ENC-002 Oracle version and hash MUST be recorded in every artifact.

GCH-ENC-003 Mismatches between two independent oracles on the validation corpus MUST fail CI (differential testing).

GCH-ENC-004 FEN en passant convention (legal vs strict FEN vs X-FEN) MUST be explicit, since python-chess exposes these variants [python-chess docs].

## 8. Observation models

### 8.1 Observation modalities

| Modality | Domain | Source | Trust tier mapping |
|---|---|---|---|
| o_board | Per-square piece identity | Rules oracle (exact) or perception | Verified (exact) / Calibrated (sensor) |
| o_opp_move | Opponent's move (UCI id or legal index) | Game interface | Verified (digital) / Calibrated (physical detection) |
| o_eval | Evaluation bin (e.g., 21 bins from -inf..+inf centipawn range, or win-prob bins) | Engine at depth d, nodes n | Declared (shallow) / Calibrated (deep) / Verified (tablebase) |
| o_tb | Tablebase result {win, draw, loss, unknown} + optional DTZ bin | Tablebase | Verified when hit |
| o_clock | Time remaining bins | Clock | Calibrated/Verified |
| o_referee (Kriegspiel) | {silent, capture_at_sq, check_dir, illegal_attempt, pawn_try} | Referee | Verified |
| o_percept (embodied) | Per-square classifier logits/confidence | Vision | Declared/Calibrated |
| o_human_signal | Draw offers, resignations, chat | Interface | Declared |

### 8.2 Likelihood A

Exact modalities: identity matrices.

Noisy perception: confusion matrices from classifier validation sets (per piece type, per lighting condition).

Evaluation observations: A_eval[bin | true_value_bin] estimated from engine-vs-tablebase or engine-depth-vs-deep-engine agreement; its sharpness depends on depth (trust tiers).

### 8.3 Trust-to-precision

Adopt GNN-Connector's tiers (T0, T1, T2) and the likelihood tempering A~ ∝ A^z(t) (categorical) or covariance inflation R~ = k(t) R (Gaussian) with configurable constants (defaults are placeholders to be calibrated).
Chess-specific tiering examples (proposed): tablebase hit = T2; engine depth >= D_high (configurable) = T1; shallow engine/static heuristic = T0.

### 8.4 Information-gathering as action

Querying engines/tablebases is an action with cost (time, nodes). The model includes u_query control factor ({none, shallow, deep, tablebase}) so that EFE selects when to compute. This formalizes metareasoning.

## 9. Preferences and objectives

### 9.1 Layered preference vector C

Terminal outcome: win (high), draw (middle), loss (low) over result or o_result modality.

Evaluation prior: soft preference over o_eval bins (prefer positive evaluation), scaled by lambda_eval.

Strategic heuristics: optional soft preferences over abstract features (material, king safety, mobility, pawn structure), scaled by lambda_heur.

Style: optional modifiers (e.g., prefer complexity, avoid early queen trades), scaled by lambda_style.

Resource: time/compute cost preferences; avoid exceeding clock thresholds.

### 9.2 Calibration of C

Terminal utilities: win = +2, draw = 0, loss = -2 in log-preference units as default (placeholder).

Evaluation preference mapped through logistic win-probability (general chess convention) with fitted slope; the slope parameter is fit from data, not assumed.

GCH-PREF-010 All preference constants MUST be declared in ModelParameters and hashed; changing them creates a new model identity.

### 9.3 Draw handling and risk

Preferences MAY include contempt parameter (prefer risk vs draw) as an offset on draw preference; documented and logged.

## 10. Opponent modeling

### 10.1 Types

Engine-level types: discretized skill levels (e.g., bins by Elo-equivalent), obtained by calibrating a reference engine's strength setting against rated play (general knowledge; calibrate empirically).

Style archetypes: clusters learned from PGN features (opening choice distribution, trade propensity, pawn-storm frequency, blunder rate, time use).

Individual players: fingerprint models with sparse data using hierarchical priors.

### 10.2 Move likelihood

For opponent type k with temperature beta_k and evaluator value v_k(pos, a) (from engine or learned value net):

```text
P(a | pos, k) = exp(beta_k * v_k(pos, a)) / sum_{a' in A_legal(pos)} exp(beta_k * v_k(pos, a'))
```

where v_k can differ per type (e.g., shallow vs deep evaluation). The likelihood is computed only over legal moves (oracle). This is the A-like mapping for o_opp_move.

### 10.3 Inference

Posterior over opp_type updated each opponent move by Bayes rule (exact for small K).

Beliefs about beta as continuous or binned factor.

Surprise flag: if observed move has extremely low likelihood under all types, mark anomaly (possible cheating/perception error/new type).

### 10.4 Exploitation vs exploration

EFE epistemic value drives probing lines that separate types; pragmatic value exploits the believed weakness. The weight between them is the standard EFE structure; no ad hoc exploration bonus.

### 10.5 Ethics note

Opponent-modeling and engine-assistance must follow fair-play rules in rated/online contexts; GNN_Chess tooling for live human play SHOULD default to analysis and offline/simulation modes (Section 22).

## 11. Hierarchical modeling details

### 11.1 Levels and time scales

| Level | State | Update rate | Role |
|---|---|---|---|
| L3 Plan | plan bin, strategic theme | every 5-10 plies or on events (pawn break, trade) | sets preferences/habit biases |
| L2 Structure | phase, pawn structure archetype, king safety, imbalance | every move | compresses features |
| L1 Tactical | full position (M5) | every ply | selects move |

### 11.2 Message passing

Top-down: priors over lower-level preferences (C_L1 = f(plan)), habit E_L1 (candidate generator weights).

Bottom-up: observed evaluation bin, tactical flags (hanging piece, fork), pawn structure changes as observations for L2/L3.

Event-driven timing: captures, checks, pawn advances trigger higher-level updates.

### 11.3 Feature extraction

Deterministic feature functions (material count, mobility via oracle, king-zone attackers, pawn structure descriptors) are part of the oracle layer; they are documented and tested; features are inputs to A of upper levels.

## 12. Planning

### 12.1 Policy space

Policy = sequence of moves of the agent (and optionally predicted opponent replies). Naive enumeration of b^T sequences is infeasible: with b ~ 35 and T = 4 own moves, ~1.5 million sequences before opponent branching.

### 12.2 Candidate generators

| Generator | Description | Notes |
|---|---|---|
| uniform_legal | All legal moves (depth 1) | Baseline, small models |
| engine_topk | Top-k moves by a UCI engine or evaluator | Strong pruning; breaks purity of "model only"; record engine id/version/trust |
| policy_net | Learned prior over moves | Requires training; hashed weights |
| tablebase | Exact optimal moves in covered endgames | Verified tier |
| hierarchical | Moves consistent with high-level plan (e.g., pawn-break moves) | Uses L3 |

### 12.3 Search algorithms

Beam over EFE: expand top-B nodes per depth by partial EFE; opponent replies via opponent model expectation or max-min (configurable).

MCTS-like with EFE backup: treat negative EFE as value; use UCB-style exploration influenced by epistemic value.

Sophisticated-inference style recursion: beliefs about future beliefs; tree search over (action, observation) branches (general knowledge; implement as bounded recursion; verify against literature before claiming equivalence).

Minimax limit: as opponent precision beta -> infinity and agent precision gamma -> infinity, the expectation reduces to minimax-like play; tests SHOULD confirm this limit on micro-models.

### 12.4 EFE computation

```text
G(π) = sum_τ [ D_KL( Q(o_τ | π) || P(o_τ) )
             + E_{Q(s_τ | π)} H[ P(o_τ | s_τ) ]
             - E_{Q(o_τ | π)} D_KL( Q(s_τ, θ | o_τ, π) || Q(s_τ, θ | π) ) ]
```

Components are reported separately per move (risk, ambiguity, epistemic). In fully observed micro-models, ambiguity ≈ 0 and epistemic reduces to opponent-type and evaluation-uncertainty information gain.

### 12.5 Terminal and bootstrap values

At horizon, bootstrap with: tablebase result (if available), evaluator bin posterior, or hierarchical value estimate; each with trust tier.

### 12.6 Resource-bounded planning

Total compute budget per move (nodes, time) is a parameter; EFE-based u_query decides allocation. Budgets logged.

### 12.7 Requirements

GCH-PLAN-001 Planners MUST only select actions with oracle-legal status.

GCH-PLAN-002 Candidate generator identity, parameters and any external engine version MUST be attested per game.

GCH-PLAN-003 Search MUST be deterministic given seed, budget and tie-breaking rule; ties broken by canonical move order.

GCH-PLAN-004 When engine-assisted generation is used, evaluation reports MUST label results "engine-assisted" and MUST NOT claim purely model-derived strength.

## 13. Engine, tablebase, book and data bridges

### 13.1 UCI/XBoard engines

Communication via UCI (python-chess supports UCI/XBoard engine communication on asyncio [python-chess docs]).

Engine runs in a leased subprocess; options (threads, hash, depth/nodes/time) recorded; evaluation outputs normalized to bins.

Engines serve as: evaluator (o_eval), candidate generator, calibration reference for opponent types, and baseline opponents.

Engine independence: the framework MUST run without any engine (pure oracle + model) for scientific baselines.

### 13.2 Tablebases and books

Syzygy-style endgame tablebases (probing available through python-chess per its docs/feature list) provide exact WDL/DTZ for covered endgames; Polyglot opening book probing is also listed in older python-chess releases. Verify availability in the pinned version.

Tablebase hits are Verified-tier observations.

Opening books supply habit priors E in the opening (with provenance of the book).

### 13.3 PGN and datasets

PGN parsing/writing with headers, comments, NAGs and variation trees (python-chess) is the primary game exchange format [python-chess docs].

Dataset adapters (Lichess-style monthly databases, TCEC/CCRL game sets, historical master games): each adapter records license, source URL, date, filters, and hashes. License terms must be verified per dataset.

Datasets feed: opponent type clustering, habit E, evaluation calibration A_eval, and benchmark suites (tactics puzzles, endgame positions).

### 13.4 Online play interfaces

Optional adapters for online platforms' bot APIs (where terms permit). Default is disabled; see fair-play policy in Section 22.

### 13.5 Physical boards and robots

Via GNN-Connector: board sensors (reed switch/hall-effect), camera pipelines, robot arms (ROS 2). S2 safety class; simulation first.

## 14. Variants and extensions

| Variant | Support plan | Notes |
|---|---|---|
| Standard chess | Core | M5-M12 |
| Chess960 (Fischer random) | Core (oracle supports it) | Castling rights encoding differs (rook files); FEN/X-FEN/Shredder FEN handling |
| Minichess (4x4, 5x5, 6x6) | M0-M1 | Own oracle needed for non-standard rules |
| Hexapawn | M0 | CI exemplar |
| Endgame suites (KPK, KRK, ...) | M2-M4 | Tablebase-verified |
| Kriegspiel | M9 | Referee model |
| Fog-of-war, atomic, antichess, crazyhouse, three-check, king-of-the-hill | Later | Oracle must support variant; python-chess lists variant support in the library (verify per variant) |
| Capablanca/Grand chess | Later | Larger boards/pieces |
| Chess with imperfect actuators (slip errors) | M10 variants | Noise in B (action execution) |
| Team chess (consultation, Scotch/bughouse) | Later | Multi-agent coupling |

## 15. Generators

### 15.1 Generator pipeline

1. Specify a model family and parameters (variant, encoding, piece set, noise levels, opponent types, hierarchy).
2. Enumerate/construct states (micro-models) or declare oracle-based transitions (large models).
3. Compute tensors (A, B, C, D, E) or tensor references; compute hashes.
4. Emit GNN Markdown with ChessBinding (and extension sections) plus sidecars.
5. Validate with GNN type checker and chess validators.
6. Register in a model manifest (family, hash, size, tier, admitted backends).

### 15.2 Determinism and identity

Model identity = hash(GNN source + sidecar hashes + oracle hash + generator version + parameters).

GCH-GEN-001 Generators MUST be deterministic; any randomness uses declared seeds.

GCH-GEN-002 Generated files MUST be committed with generator provenance in the footer and signature fields (GNN exemplars include Footer and Signature sections).

### 15.3 Size accounting

Generators MUST emit a size report: number of states, actions, observation values, tensor sizes (dense vs sparse), estimated memory, and the admission outcome per backend. Example guidance (computed): naive 13-valued 64-square product has ~10^71 raw joint states, so it is never materialized.

### 15.4 Micro-model enumeration algorithm (M2-M4)

1. Enumerate piece placements; filter illegal positions via oracle.
2. Apply symmetry canonicalization; build index maps.
3. For each (state, action) compute next state via oracle; for adversary moves, either (a) include opponent as environment with stochastic policy (uniform, optimal-tablebase, softmax) or (b) treat as coupled agent.
4. Terminal states absorbing; fill B accordingly.
5. Build A (identity or noisy), C (terminal + step cost), D (start distribution), E (legal mask or uniform over legal).
6. Verify column-stochasticity and legality coverage.

### 15.5 Large-model generation

For M5+ no dense tensors are emitted: the generator emits per-square local factor definitions, the oracle contract, hashes, and calibration tables (A_eval, opponent type likelihood parameters, confusion matrices).

## 16. Validators

### 16.1 Chess correctness

| Check | Method |
|---|---|
| Perft | Node counts from standard test positions to chosen depths; start position reference counts 20, 400, 8,902, 197,281 (depths 1-4; re-verify in tests) |
| Differential oracle test | Two independent oracles agree on legal move sets over a large FEN corpus |
| FEN round-trip | FEN to Position to FEN (with declared en passant convention) |
| PGN round-trip | PGN to game tree to PGN preserves moves, headers, comments |
| SAN/UCI consistency | parse_san(san(m)) == m for all legal moves |
| Terminal detection | Checkmate, stalemate, insufficient material, 50-move, repetition rules on curated cases |
| Tablebase agreement | Micro-model values equal tablebase WDL/DTZ classes |
| Symmetry soundness | Canonicalization preserves legal-move structure and game value |
| Orientation | B tensor orientation and column-stochasticity per GNN contract |

### 16.2 Model-level checks

Reachability: all states reachable from D or declared unreachable.
Absorbing terminal states with correct preferences.
Legality mask coverage: every legal action has nonzero habit mass; every illegal action has zero.
Observation likelihood normalization.
Opponent likelihood normalization over legal moves.

### 16.3 Requirements

GCH-VAL-001 No model MAY be marked admissible unless perft and round-trip checks pass for its oracle and variant.

GCH-VAL-002 Validation outputs MUST be machine-readable and attached to attestations.

## 17. Learning and calibration

### 17.1 What can be learned

| Parameter | Data | Method |
|---|---|---|
| Opponent type priors | PGN corpora clustered by features | Mixture modeling; hierarchical priors |
| Temperature beta per type | Games vs reference evaluator | Maximum likelihood over legal-move softmax |
| A_eval | Engine (depth d) vs deep reference or tablebase | Counting/confusion estimation with smoothing |
| Perception confusion | Labeled board images | Confusion matrix per class |
| Habit E | Opening books, player repertoires | Frequency with Dirichlet smoothing |
| Preference slopes | Outcomes vs evaluation | Logistic regression of win probability on evaluation |

### 17.2 Online learning

Dirichlet updates for A/B/D where GNN's learning contract admits; otherwise batch refit with new model identity.

### 17.3 Calibration reports

Expected calibration error (ECE), Brier score and log-loss for opponent-type posteriors and evaluation predictions; reliability diagrams; per-trust-tier breakdown.

## 18. Evaluation harness

### 18.1 Metrics

| Category | Metrics |
|---|---|
| Correctness | Illegal move rate; perft pass; round-trip pass |
| Endgame optimality | WDL accuracy; DTM/DTZ regret; moves-to-mate vs optimal |
| Strength | Score vs graded reference opponents over matched openings, with confidence intervals; Elo-style estimates reported with uncertainty |
| Move agreement | Top-1/Top-3 agreement with reference engine (informational) |
| Opponent inference | Posterior accuracy, calibration, time-to-identify |
| Epistemic behavior | Frequency/benefit of probing moves; information gain per move |
| Compute | Nodes, wall time, memory per move |
| Interpretability | Fraction of moves with complete EFE decomposition; explanation stability across seeds |
| Robustness | Performance under perception noise, evaluator noise, time pressure |

### 18.2 Experimental protocol

Fixed opening suites (balanced openings) with colour reversal.
Seeds fixed and logged; at least N games per pairing (N chosen by power analysis, not assumed).
Report confidence intervals; no claims of Elo without sufficient games.
Separate "engine-assisted" and "model-only" tracks.

### 18.3 Ablations

Remove epistemic term; remove opponent model; remove hierarchy; vary precision gamma; vary trust constants; vary candidate generator k; vary horizon.

### 18.4 Baselines

Random legal; greedy material; fixed-depth alpha-beta engine at several limits; tablebase-perfect in endgames; plain minimax limit of the agent.

## 19. Visualization and outputs

Board renderings: SVG/PNG boards from FEN; overlays for belief marginals per square, attack maps, candidate move arrows with EFE colors.
Belief dashboards: opponent-type posterior over time; evaluation-bin belief; plan-bin belief.
EFE decomposition: stacked bars (risk, ambiguity, epistemic) for top-k moves.
Annotated PGN: python-chess-style PGN with comments carrying belief summaries and EFE values; variation trees for considered alternatives (PGN supports comments, NAGs and variations [python-chess docs]).
Graph views: Mermaid/DOT for hierarchical models and factor graphs; GNN-generated documentation pages.
Reports: per-game and per-experiment reports with provenance, hashes, metrics and plots (Markdown/HTML/PDF).
Sonification (optional): map belief/EFE trajectories to audio via GNN's audio step.

## 20. Interfaces

### 20.1 CLI

```text
gnn-chess gen --family M3 --variant standard --pieces KRvK --out models/krk/
gnn-chess validate models/krk/model.md --perft --roundtrip --tablebase
gnn-chess play --white models/m5_white.md --black engine:<name> --games 100 --seed 7 --out runs/
gnn-chess analyze --pgn game.pgn --model models/m8.md --annotate
gnn-chess learn --pgn corpus.pgn --target opponent --out learned/
gnn-chess eval --suite endgames --model models/m4.md
gnn-chess report runs/<id>
```

### 20.2 Python API

gnn_chess.generate(family, **params), gnn_chess.validate(model), gnn_chess.Agent.from_model(path).select_move(fen), gnn_chess.analyze(pgn, model).

### 20.3 MCP tools

chess_generate_model, chess_validate, chess_analyze_position (returns top-k with EFE decomposition), chess_explain_move, chess_opponent_posterior, chess_eval_suite. Read-only by default; any tool that plays on external platforms is disabled by default.

### 20.4 GUI

Interactive board with belief overlays, move suggestions and EFE breakdown; model parameter sliders (gamma, lambda_eval, k); step-through of agent reasoning.

### 20.5 UCI shim (optional)

Expose the agent as a UCI engine for use in standard GUIs for offline analysis and testing; MUST label itself clearly as GNN_Chess.

## 21. Pipeline integration with GNN

Models are standard GNN files with additional sections; run through GNN steps (parse, type-check, validate, export, visualize, render, execute, analyze, report).

GNN_Chess provides a thin step set (own numbering) for generation, chess validation, play, evaluation and report; it SHOULD NOT modify GNN's numbered steps.

Backend admission: for M0-M3 (small), use PyMDP/JAX/ActiveInference.jl/RxInfer paths; for M4+ use sidecar-capable backends or custom planner plugin; otherwise outcome unsupported with explanation (consistent with GNN's explicit unsupported render status).

Outputs follow GNN's current-run index convention; reports consume only current-run evidence.

Proposed GNN_Chess steps:

| Step | Name |
|---|---|
| K0 | preflight (oracle, engines, tablebases) |
| K1 | generate models |
| K2 | validate (GNN + chess) |
| K3 | admit (backend matrix) |
| K4 | render/execute via GNN |
| K5 | play/evaluate |
| K6 | learn/calibrate |
| K7 | visualize/annotate |
| K8 | report/attest |

## 22. Safety, fair play, security and ethics

Fair play: Using engine-assisted tools during rated human play violates the rules of most platforms and federations. GNN_Chess defaults to offline analysis and simulated opponents; connectors to live platforms are disabled by default and, if enabled, MUST be used only on bot-designated accounts where permitted.

No deception tooling: no features to disguise engine use or evade detection.

Data privacy: game datasets may contain personal identifiers; adapters SHOULD strip or hash player names unless the license permits otherwise.

Security: engines and tools run in leased subprocesses; PGN/FEN parsers with size limits; no pickle; no network by default; signed attestations.

Embodied safety (M10): robot arm motions simulated first; S2 gating per GNN-Connector; physical collision and pinch hazards require mechanical safeguards outside software.

Cognitive-security angle (research note): chess is a controlled testbed for adversarial inference, deception detection (bluffs, traps), trust-weighted evidence and opponent modeling, with transferable methods to adversarial information environments.

## 23. Testing, CI and reproducibility

| Layer | Content |
|---|---|
| Unit | Encoders, symmetry, move indexing, trust math, likelihood normalization |
| Property-based | Random legal play sequences; invariants (piece counts, king presence, legal move sets); FEN/PGN round-trips |
| Contract | GNN section schema, tensor orientation, admission outcomes |
| Golden | Fixed small models and expected policies |
| Differential | Oracle vs alternative oracle; engine vs oracle legality |
| Endgame | Tablebase WDL/DTZ agreement for M2-M4 |
| Integration | Generate, validate, render, execute, analyze for M0-M3 end-to-end |
| Regression | Game-level determinism with seeds |
| Performance | Nodes/s, memory; recorded from measured runs only |
| Security | Malformed FEN/PGN fuzzing; subprocess limits |

Quality gates mirror GNN: lint/format, type check, tests under a coverage floor, doc/terminology audits, license audit, SBOM.

## 24. Licensing and legal

Chessference-authored code, documentation, and GNN model declarations use
the [MIT license](LICENSE).

The pinned Generalized Notation Notation (GNN) v6.0.0 tooling is Apache-2.0.
The upstream specification and prose documentation are generally CC-BY-4.0.
The [licensing guide](docs/licensing.md) links to the upstream file-specific
licensing rules and identifies the terms for each component.

Chessference uses the GPL-3.0-or-later `chess` package (python-chess) as a
development dependency for differential tests and optional research
comparisons. Check the terms of any optional third-party engine before
distributing combined artifacts.

Datasets carry their own licenses; manifest records license per dataset.

This is not legal advice.

## 25. Repository layout

```text
GNN_Chess/
├── README.md, SPEC.md (this document), ARCHITECTURE.md, SECURITY.md, CONTRIBUTING.md, CHANGELOG.md
├── pyproject.toml, uv.lock, justfile, run.sh
├── spec/                       JSON Schemas: chess-binding, transition-oracle, model-manifest, game-record
├── src/gnn_chess/
│   ├── oracle/                 interface.py, pychess_adapter.py, minimal_oracle.py, perft.py
│   ├── encode/                 square_factor.py, piece_centric.py, abstract_features.py, symmetry.py, moves.py
│   ├── generate/               m0_hexapawn.py, m1_minichess.py, m2_kpk.py, m3_krk.py, m4_endgames.py,
│   │                           m5_full.py, m6_opponent.py, m7_eval.py, m8_hier.py, m9_kriegspiel.py, m10_percept.py,
│   │                           m11_multiagent.py, m12_learning.py, emit_gnn.py, sidecar.py
│   ├── validate/               chess_checks.py, model_checks.py, differential.py, tablebase_checks.py
│   ├── plan/                   candidates.py, beam.py, mcts_like.py, sophisticated.py, efe.py, budget.py
│   ├── opponent/               types.py, likelihood.py, inference.py, fingerprints.py
│   ├── engines/                uci_runner.py, tablebase.py, book.py, calibrate.py
│   ├── data/                   pgn_ingest.py, datasets.py, licenses.py
│   ├── learn/                  fit_opponent.py, fit_eval.py, fit_confusion.py, calibration.py
│   ├── eval/                   tournament.py, metrics.py, ablations.py, reports.py
│   ├── viz/                    board_svg.py, belief_maps.py, efe_plots.py, pgn_annotate.py
│   ├── interfaces/             cli.py, api.py, mcp_server.py, gui.py, uci_shim.py
│   └── safety/                 fairplay.py, subprocess_lease.py, sanitize.py
├── models/                     generated GNN models + sidecars + manifests
├── examples/                   hexapawn/, kpk/, krk/, strategic_3state/, opponent_pomdp/, kriegspiel/
├── tests/                      unit/, property/, contract/, golden/, differential/, endgame/, integration/, security/
├── docs/                       tutorials, theory (EFE for chess), data licenses, fair-play policy
└── scripts/                    audits, perft runner, corpus fetchers (offline-first), SBOM
```

## 26. Delivery roadmap

| Phase | Scope | Duration (planning estimate) | Exit criteria |
|---|---|---|---|
| P0 | Oracle interface, perft, FEN/PGN round-trips, repo skeleton, CI | 3-4 weeks | Perft and round-trip suites green |
| P1 | M0 Hexapawn and 3-state strategic exemplar; generator pipeline; GNN validation; render/execute on small backends | 3-4 weeks | End-to-end run with attestation |
| P2 | M2 KPK, M3 KRK exact models with tablebase check; sidecar proposal drafted for GNN | 6-8 weeks | Optimal-result-class agreement |
| P3 | M5 full-board oracle model + candidate generators + beam/EFE planner; engine bridge | 8-10 weeks | Zero illegal moves; baseline tournament vs graded opponents |
| P4 | M6/M7 opponent and evaluation-uncertainty models; learning from PGN; calibration | 8-10 weeks | Calibrated posteriors; ablation report |
| P5 | M8 hierarchy; visualization; annotated PGN; GUI | 8-10 weeks | Hierarchical vs flat ablation |
| P6 | M9 Kriegspiel; M10 embodied (simulation) | 10-14 weeks | Referee-observation model runs; perception noise study |
| P7 | M11 multi-agent; M12 learning loops; manuscript | ongoing | Public release and archive |

Estimates are planning guesses (one to two engineers), not measured.

## 27. Risks and open questions

| Risk / question | Impact | Mitigation |
|---|---|---|
| GNN lacks sidecar/oracle support | High | Draft GNN extension proposals (TensorRef, TransitionOracle); in the interim restrict to inline models and custom planner plugin; mark outcomes unsupported honestly |
| Scalability of EFE planning | High | Candidate generators, beam/MCTS-like search, bounded horizon, hierarchical abstraction |
| Strength vs. interpretability tension | Medium | Separate tracks; report both |
| Engine licensing (GPL) | Medium | Process isolation; legal review |
| Fair-play misuse | Medium | Offline defaults; documentation; no evasion features |
| Overclaiming equivalence with minimax/MCTS | Medium | Only claim limit-case equivalence where tested |
| Opponent-type identifiability from short games | Medium | Hierarchical priors, probing moves, report posterior uncertainty |
| Trust constants arbitrary | Medium | Calibrate on engine-vs-tablebase data |
| Unknown GNN parser behavior on extension sections | Medium | Test; request upstream support |

Open questions:

- Should chess-specific sections (ChessBinding) be upstreamed into GNN as optional typed sections?
- How should GNN represent dynamic legal-move action sets (varying size per state)?
- What is the best discretization of evaluation (centipawns vs win probability bins) for A_eval?
- Can sophisticated-inference style recursion be expressed within GNN's existing planning contracts?
- Which tablebase coverage is feasible locally (storage) for validation?
- Is a Kriegspiel particle-belief backend within GNN's admitted scope, or a separate backend?

## 28. Appendix A: Complete small exemplar (strategic 3-state model)

This is an illustrative hand-authored abstraction (not fitted to data). It models the evaluation regime of a game as three hidden states and three strategic stances, with a noisy evaluation-bin observation. It follows the structure and tensor orientation of GNN's two-state exemplar. All B slices are column-stochastic (columns sum to 1 over next states).

The document is committed as [`src/gnn_chess/models/strategic_regime.gnn.md`](src/gnn_chess/models/strategic_regime.gnn.md) with a `ChessBinding` section added.

Column-stochasticity check (action 0, rows=next, cols=previous): col0 = 0.7+0.3+0.0 = 1; col1 = 0.1+0.8+0.1 = 1; col2 = 0.0+0.3+0.7 = 1. Action 1: 0.8+0.2+0 = 1; 0.15+0.7+0.15 = 1; 0+0.2+0.8 = 1. Action 2: 0.6+0.1+0.3 = 1; 0.3+0.3+0.4 = 1; 0.1+0.2+0.7 = 1. A columns: 0.7+0.2+0.1 = 1; 0.2+0.6+0.2 = 1; 0.1+0.2+0.7 = 1.

Interpretation: "attack" widens the outcome distribution (more chance to jump to better or stay worse), "consolidate" narrows it. With C favoring positive evaluations and D centered on "equal", EFE trades risk-seeking against ambiguity reduction; the agent's choice depends on gamma and current belief. Behavior should be verified by running the model, not assumed.

## 29. Appendix B: Proposed full-chess skeleton (M5, oracle tier)

```markdown
## ModelName
Chess M5 Full Board (Oracle Transition)

## ChessBinding
- variant: standard
- encoding: square_factor
- rules_oracle: {name: python-chess-adapter, version: "<pin>", hash: "sha256:..."}
- history_policy: oracle_adjudicated
- action_encoding: legal_list_sorted_uci

## StateSpaceBlock
sq[64,13,type=categorical]        # 64 square factors, 13 values each (conceptual declaration)
turn[2,type=categorical]
castle[4,2,type=categorical]
ep[9,type=categorical]
clock[8,type=categorical]         # binned halfmove clock
res[4,type=categorical]
o_board[64,13,type=categorical]
o_opp_move[M,type=categorical]    # M = dynamic legal list at the position
o_eval[21,type=categorical]
u_query[4,type=categorical]       # none | shallow | deep | tablebase
...
## TransitionOracle
...
## LegalityMask
...
```

The exact declaration syntax for factor arrays and dynamic-size modalities is [GNN-EXT] and must be reconciled with GNN's factored-model contract before implementation.

## 30. Appendix C: Worked complexity accounting

| Quantity | Value | Source/status |
|---|---|---|
| Legal positions | (4.822 +/- 0.028) x 10^44 | Tromp and Osterlund via Shannon-number references |
| Raw 13-valued 64-square encoding | 13^64 ≈ 10^71.29 | Computed here |
| Gap vs legal positions | ≈ 10^26.6 | Computed here (71.29 - 44.68) |
| Branching factor | ~35 average | Allis via references |
| Game-tree lower bounds | 10^120 (Shannon), >= 10^123 (Allis) | References |
| Raw KRK placements | 64 x 63 x 62 = 249,984 per side to move; 499,968 with side to move | Computed here (before legality/symmetry) |
| Policies of length 4 at b=35 | 35^4 = 1,500,625 | Arithmetic |
| Policies of length 6 at b=35 | 35^6 ≈ 1.84 x 10^9 | Arithmetic |

## 31. Appendix D: Experiment catalogue (first ten)

- E1 Hexapawn: exact EFE policy equals solved optimal play; vary gamma, show minimax limit.
- E2 KPK: agent attains tablebase WDL on all enumerated starts.
- E3 KRK: moves-to-mate regret vs optimal as a function of horizon and precision.
- E4 Evaluation-query metareasoning: EFE-chosen engine queries vs fixed-depth always-on.
- E5 Opponent typing: simulated opponents with known types; time-to-identify; calibration.
- E6 Probing moves: does epistemic value select discriminating lines, and does it pay off?
- E7 Hierarchy ablation: flat M5 vs M8 under equal compute.
- E8 Kriegspiel: information-gathering attempts vs baseline heuristics.
- E9 Perception noise: robustness curve vs confusion rate with trust-weighting on/off.
- E10 Human-style fitting: habit E and temperature from PGN; predictive log-loss on held-out games.

## 32. Sources and verification status

Read/fetched in the drafting session:

- GNN README, ARCHITECTURE.md and the two-state bistable exemplar (syntax and tensor orientation): <https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation>
- python-chess documentation (features: move generation/validation, FEN/X-FEN/Shredder FEN, SAN, UCI, PGN with variations/comments/NAGs, UCI/XBoard engines, Chess960): <https://python-chess.readthedocs.io/en/stable/>; core: <https://python-chess.readthedocs.io/en/latest/core.html>; PGN: <https://python-chess.readthedocs.io/en/latest/pgn.html>
- Shannon number and position estimates: <https://en.wikipedia.org/wiki/Shannon_number>; legal-position summary: <https://www.chessworld.net/how-many-legal-chess-positions-are-there.asp>; complexity discussion: <https://blogdungaucher.com/en/blog/chess-algorithmic-complexity/>
- Embodied chess with foundation models and robot arms (context for M10): <https://aws.amazon.com/blogs/machine-learning/embodied-ai-chess-with-amazon-bedrock/>
- Active inference background: <https://arxiv.org/abs/2401.12917>; learned generative state-space models for active inference: <https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2020.574372/full>

Not verified in the drafting session (general knowledge; verify before relying): licenses (python-chess, Stockfish, datasets); Syzygy and Polyglot availability in pinned versions; UCI engine strength options; perft reference values; variant rule details (Hexapawn, minichess, Kriegspiel); AlphaZero encodings; sophisticated-inference equivalences; maximum legal moves per position (218).

Verified in this repository since: the perft reference values used (start position depths 1-4 and five further positions, cross-checked against python-chess; a mistyped position-5 FEN was caught this way), the Hexapawn rules and second-player win, and python-chess's licence as declared in its package metadata (GPL-3.0-or-later).
