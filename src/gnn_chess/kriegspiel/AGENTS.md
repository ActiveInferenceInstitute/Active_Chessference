# src/gnn_chess/kriegspiel — agent guidance

Blind KRK Kriegspiel (family M9). White's king and rook against a Black king
that White cannot see; the belief over its square is exact.

- `rules.py` is the material-specific fast form of the rules. Every function
  is checked against `gnn_chess.oracle` in `tests/test_kriegspiel.py`; the
  oracle stays the source of truth. Keep the referee conventions in its
  docstring and in `docs/hidden_information.md` in step.
- `tensors.py` evaluates the seven position-dependent tensors of the document
  at one placement of White's pieces, for the heatmaps and the model
  explorer. It is not hashed and feeds nothing back into play.
- `rules.py`, `belief.py` and `agent.py` are hashed into
  `chess:kriegspiel_hash` of `kriegspiel_krk_m9.gnn.md`: after editing any of
  them run `gnn-chess generate` in the same change.
- The defender model must keep every legal move in its support
  (`p_capture < 1`), or the filter can drop the true square.
- Agents bind from the GNN document (`binding.agent_from_model`); preference
  constants live in `generate/kriegspiel.py`, never in the agent.
