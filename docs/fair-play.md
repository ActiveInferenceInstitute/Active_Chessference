# Fair play and safety

Following SPEC §22:

- **Offline by default.** The package has no connector to any online playing
  platform. The UCI shim is for local analysis in standard GUIs and identifies
  itself as `Active_Chessference GNN agent <version>`.
- **No assistance during rated play.** Using the agent, or any engine, to
  assist a human in rated or competitive games breaks the rules of most
  platforms and federations. The project does not support that use.
- **No deception tooling.** No feature disguises engine use or evades
  detection, and none will be accepted.
- **Leased subprocesses.** External engines run through `UCIEngine` with
  CPU-time and memory limits; their runtimes are never imported.
- **Untrusted input.** PGN input is size-limited (`MAX_PGN_BYTES`) and parsed
  without code execution; FEN is validated field by field.
- **Privacy.** No player data is collected or shipped.
