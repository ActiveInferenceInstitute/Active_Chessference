# src/gnn_chess/dashboard — agent guidance

Loopback web dashboard (SPEC §20.4): play the GNN agent, analyse a FEN,
inspect every packaged GNN model, play the exact Hexapawn agent.

- `sessions.py` holds all game logic and JSON serialisation, independent of
  HTTP; `server.py` is routing only. Test logic through `sessions.py` and the
  wire through `tests/test_dashboard.py` (ephemeral port).
- Standard library only (`http.server`); no runtime dependency, no CDN. Assets
  live in `web/` and ship in the wheel. Keep the CSP strict: no inline scripts
  or style attributes (set styles through the CSSOM).
- Bind loopback by default; `DashboardServer` refuses other hosts unless
  `allow_remote=True` (CLI `--allow-remote`). Requests must name a loopback
  `Host` (DNS-rebinding guard), carry no foreign `Origin`, and send POST
  bodies as `application/json`; keep these checks when adding routes.
- The oracle decides legality: the server rejects illegal moves with HTTP 400.
- The model inspector must stay generic: it reads the manifest, the parsed
  document and `gnn_chess.gnn.families.check`, so new families appear without
  code changes here.
