"""Literature reference magnitudes (log10), each tied to a bibliography key.

These are cited values, not measurements; the figures draw them as reference
lines beside the sizes this repository measures or computes exactly.
"""

from __future__ import annotations

import math

#: (label, log10 value, bibliography key in docs/manuscript/references.bib)
REFERENCES: tuple[tuple[str, float, str], ...] = (
    ("Legal chess positions, (4.822 ± 0.028)×10^44", math.log10(4.822e44), "tromp2022positions"),
    ("Shannon game-tree estimate, 10^120", 120.0, "shannon1950programming"),
    ("Allis game-tree lower bound, 10^123", 123.0, "allis1994searching"),
)

#: Raw square-factor encoding: 13 values on each of 64 squares (SPEC §0.1, computed).
RAW_ENCODING_LOG10 = 64 * math.log10(13)

#: The position with the most legal moves known (218), used to bound ``num_legal_moves``.
MAX_MOVES_FEN = "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1"
MAX_LEGAL_MOVES = 218
