# Legal moves and verification of the rules oracle {#sec:oracle}

## Rules-oracle interface and game history {#sec:oracle-interface}

A pure function computes legal moves in canonical sorted-UCI order.
`push` returns the successor position. The game layer also retains the
history used for repetition. These operations define the rule state in
the decision model (@sec:supp-formalism-state). The implemented orthodox
termination rules cover checkmate, stalemate, insufficient material, the seventy-five-move rule
and fivefold repetition end the game automatically. The fifty-move rule and
threefold repetition are claimable, and the agents' history policy
(`oracle_adjudicated`) claims them. The oracle also writes FEN under an
explicit en passant convention, SAN with disambiguation following the PGN
standard, and PGN with comments, numeric annotation glyphs and nested
variations.

## Validation against reference counts and python-chess {#sec:oracle-validation}

The oracle is checked against reference counts and an independent
implementation. Perft node counts on six standard
positions match their references at every depth checked ({{PERFT_CHECKS}}
position-depth pairs). One reference FEN, recalled incorrectly at first, was
caught because the independent oracle disagreed with the constant, not with
our generator. A differential check uses python-chess as an independent
oracle for legal-move sets, FEN and SAN at every ply of
{{DIFF_GAMES}} random games ({{DIFF_PLIES}} plies) and finds
{{DIFF_MISMATCHES}} mismatches. That check found two real defects during
development: an insufficient-material rule for opposite-coloured bishops, and
SAN disambiguation order. Both were fixed before any agent result was recorded.
The checked perft positions and sampled plies bound the scope of this
differential evidence. They complement the family-specific checks on
the smaller enumerated games.
