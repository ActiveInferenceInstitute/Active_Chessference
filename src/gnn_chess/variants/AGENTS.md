# src/gnn_chess/variants — agent guidance

Non-standard rule sets with their own oracles (SPEC §14).

- Hexapawn: rules, reachable-state enumeration, negamax solver. The M0 model
  generator derives every tensor from this module.
- A new variant needs its own oracle, an independent solver or perft check,
  and tests before any model is generated from it.
- `minichess.py`: generic W x H engine (Gardner 5x5 by default; Mhalla and Prost
  2013 rule set). Its 8x8 configuration must keep matching the standard oracle
  on positions without castling rights or an en passant square, and the
  Gardner perft counts are cross-checked against an independent naive generator
  (`tests/test_minichess.py`). Editing it changes the M1 rules digest; regenerate.
