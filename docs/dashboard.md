# Interactive dashboard

A loopback web application for playing and inspecting the GNN agents (SPEC
§20.4). It uses the Python standard library only (`http.server`), so it adds
no runtime dependency, and all of its JavaScript, CSS and SVG ship in the
wheel. It never loads anything from a CDN.

```bash
uv run --locked --no-sync gnn-chess dashboard            # http://127.0.0.1:8765/
uv run --locked --no-sync gnn-chess dashboard --port 9000
uv run --locked --no-sync python -m gnn_chess.dashboard  # same server, default port
```

The server binds to the loopback interface. `gnn-chess dashboard` refuses any
other host unless `--allow-remote` is given, because the dashboard has no
authentication. Binding alone does not stop a web page from reaching a
loopback port (DNS rebinding, cross-site POSTs), so the server also answers
403 for a non-loopback `Host` or a foreign or opaque (`null`) `Origin`.
`--allow-remote` permits other host names and keeps the same-origin check.
The dashboard is an analysis tool and must not be used during rated play
([fair-play.md](fair-play.md)).

## Views

| View | What it shows |
|---|---|
| Play | A game against the full-board agent (`full_board_m5`). Choose your colour and the planning horizon (1–3 plies). Squares are keyboard-focusable buttons; legal targets come from the rules oracle, and the server rejects illegal moves. After each agent move the view shows the ranked EFE decomposition of its top eight moves (table plus a chart of each move's difference from the chosen one: Δ expected cost, −Δ epistemic, Δ future, ΔG), arrows for its top three moves, and the opponent-type posterior after each of your moves. *Suggest* evaluates the side to move with a uniform type prior. *Export PGN* downloads the game with a decomposition comment on every agent move. *Undo* takes back your last move and recomputes the posterior. |
| Analyze | A FEN in, ranked moves with their decomposition and arrows out. |
| Models | Every packaged GNN document from `manifest.json`: family, tier, origin, SHA-256, the parser identity, the variables with their dimensions and ontology terms, every inline tensor as a heatmap (3-D tensors by slice), `ModelParameters`, `ChessBinding`, the family conformance result from `gnn_chess.gnn.families.check`, and the raw source. New families appear without code changes. |
| Hexapawn | A game against the exact M0 agent, with the agent's `G` and `Q` for every legal slot at its last decision. |

The page follows the system's light or dark preference and works at phone
width.

## API

Every POST requires a matching `Origin` (for example, `http://127.0.0.1:8765`
for the default server), `Content-Type: application/json` and a JSON object
with an explicit length of at most 64 KiB. Send `{}` for actions with no
arguments. GET and HEAD may omit `Origin`. Errors return `{"error": message}`
with status 400 (empty or invalid body, illegal move, malformed FEN),
403 (rejected host or origin), 404 (unknown session, model or route),
415 (missing or unsupported media type) or 500.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/health` | | version and the verified GNN parser identity |
| POST | `/api/session` | `{color, horizon}` (your colour) | game state, `201` |
| GET | `/api/session/<id>` | | game state |
| POST | `/api/session/<id>/move` | `{uci}` | game state after your move and the agent's reply |
| POST | `/api/session/<id>/undo` | `{}` | game state |
| POST | `/api/session/<id>/suggest` | `{}` | `{ranked}` for the side to move |
| GET | `/api/session/<id>/pgn` | | annotated PGN (`text/plain`) |
| POST | `/api/analyze` | `{fen, horizon, top}` | position and `ranked` moves |
| GET | `/api/models` | | `{models}` from the manifest |
| GET | `/api/models/<name>` | | sections, variables, tensors, bindings, conformance, source |
| POST | `/api/hexapawn` | `{color}` | Hexapawn state, `201` |
| GET | `/api/hexapawn/<id>` | | Hexapawn state with the agent's `g_table` |
| POST | `/api/hexapawn/<id>/move` | `{uci}` | Hexapawn state after your move and the agent's reply |

A game state carries `fen`, `board` (64 square codes), `turn`, `legal` (UCI,
SAN, from, to, promotion), `history`, `outcome`, `type_names`, `beliefs` (the
prior, then the posterior after each of your moves) and `last_decision` (the
chosen move, the belief it was made under, and `ranked` rows with `G`,
`expected_cost`, `epistemic`, `future`, `risk`, `ambiguity`, `evaluation`,
`outcome` and `q`).

Sessions live in memory: at most 64, with the oldest evicted first, and each
has a lock, so concurrent requests on one game are serialised.

## Screenshots

`scripts/screenshot_dashboard.py` starts the server on an ephemeral port and
drives it in the pre-installed Chromium through Playwright (node). It plays
two moves and writes `output/figures/dashboard.png` at device scale factor 2.
`--phone` adds a 390-pixel-wide capture and fails if the page scrolls
horizontally; `--dark` adds a dark-mode capture of the model inspector. The
script exits non-zero on any page error. Screenshots are review aids and are
not committed.

```bash
uv run --locked --no-sync python scripts/screenshot_dashboard.py --phone --dark
```

## Tests

`tests/test_dashboard.py` starts the server on an ephemeral loopback port and
exercises every route over HTTP: game flow, illegal-move and malformed-input
rejection, undo, suggestion, PGN export, analysis, the model inspector on
every packaged model, a full Hexapawn game against the exact agent (won by
Black), loopback enforcement, `Host`/`Origin` and media-type checks, and the
session cap.
