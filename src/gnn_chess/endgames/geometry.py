"""Board geometry for the K+X vs K endgames: indexing, attack tables, symmetries.

A position is a raw index ``((stm * 64 + wk) * 64 + bk) * 64 + x`` where
``stm`` is the side to move (0 White, 1 Black), ``wk``/``bk`` are the king
squares and ``x`` is the square of White's single extra piece (queen, rook or
pawn). Squares use the oracle's convention ``a1 = 0 … h8 = 63``. Black only
ever has its king, so the stronger side is always White.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

RAW_SIZE = 2 * 64 * 64 * 64
HALF = 64 * 64 * 64
SQUARES = np.arange(64, dtype=np.int64)
FILE = SQUARES & 7
RANK = SQUARES >> 3

IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

_KING_STEPS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


def raw_index(
    stm: IntArray | int, wk: IntArray | int, bk: IntArray | int, x: IntArray | int
) -> IntArray:
    return np.asarray(((np.asarray(stm) * 64 + wk) * 64 + bk) * 64 + x, dtype=np.int64)


def decompose(index: IntArray) -> tuple[IntArray, IntArray, IntArray, IntArray]:
    index = np.asarray(index, dtype=np.int64)
    return index >> 18, (index >> 12) & 63, (index >> 6) & 63, index & 63


def _build_king_targets() -> NDArray[np.int64]:
    table = np.full((64, 8), -1, dtype=np.int64)
    for sq in range(64):
        f, r = sq & 7, sq >> 3
        for d, (df, dr) in enumerate(_KING_STEPS):
            if 0 <= f + df < 8 and 0 <= r + dr < 8:
                table[sq, d] = (r + dr) * 8 + f + df
    return table


KING_TARGETS = _build_king_targets()
_CHEBYSHEV = np.maximum(
    np.abs(FILE[:, None] - FILE[None, :]), np.abs(RANK[:, None] - RANK[None, :])
)
KING_ADJ: BoolArray = _CHEBYSHEV == 1


def _line_tables() -> tuple[BoolArray, BoolArray, NDArray[np.uint64]]:
    rook = np.zeros((64, 64), dtype=bool)
    queen = np.zeros((64, 64), dtype=bool)
    between = np.zeros((64, 64), dtype=np.uint64)
    for a in range(64):
        fa, ra = a & 7, a >> 3
        for b in range(64):
            if a == b:
                continue
            fb, rb = b & 7, b >> 3
            df, dr = fb - fa, rb - ra
            straight = df == 0 or dr == 0
            diagonal = abs(df) == abs(dr)
            if not (straight or diagonal):
                continue
            rook[a, b] = straight
            queen[a, b] = True
            steps = max(abs(df), abs(dr))
            sf, sr = (df > 0) - (df < 0), (dr > 0) - (dr < 0)
            mask = 0
            for k in range(1, steps):
                mask |= 1 << ((ra + k * sr) * 8 + fa + k * sf)
            between[a, b] = mask
    return rook, queen, between


LINE_ROOK, LINE_QUEEN, BETWEEN = _line_tables()

# PAWN_ATTACKS_WHITE[x, t]: a white pawn on x attacks t.
PAWN_ATTACKS_WHITE = np.zeros((64, 64), dtype=bool)
for _sq in range(8, 56):
    _f = _sq & 7
    if _f > 0:
        PAWN_ATTACKS_WHITE[_sq, _sq + 7] = True
    if _f < 7:
        PAWN_ATTACKS_WHITE[_sq, _sq + 9] = True

BIT = np.left_shift(np.uint64(1), np.arange(64, dtype=np.uint64))


def _transforms() -> NDArray[np.int64]:
    """The 8 symmetries of the square (dihedral group D4) as square permutations.

    Order: identity, file mirror, rank mirror, both, transpose, and the three
    compositions. Index 1 (file mirror) is the only one valid with a pawn.
    """
    out = np.zeros((8, 64), dtype=np.int64)
    maps: tuple[Callable[[int, int], tuple[int, int]], ...] = (
        lambda f, r: (f, r),
        lambda f, r: (7 - f, r),
        lambda f, r: (f, 7 - r),
        lambda f, r: (7 - f, 7 - r),
        lambda f, r: (r, f),
        lambda f, r: (7 - r, f),
        lambda f, r: (r, 7 - f),
        lambda f, r: (7 - r, 7 - f),
    )
    for t, fn in enumerate(maps):
        for sq in range(64):
            nf, nr = fn(sq & 7, sq >> 3)
            out[t, sq] = nr * 8 + nf
    return out


TRANSFORMS = _transforms()
INVERSE = np.argsort(TRANSFORMS, axis=1)


def uci_key(origin: IntArray, target: IntArray, promotion: IntArray | int = 0) -> IntArray:
    """Integer key that sorts exactly like the UCI string (file, rank, file, rank, promo).

    ``promotion`` uses the UCI letter order: 0 none, 1 b, 2 n, 3 q, 4 r.
    """
    origin = np.asarray(origin)
    target = np.asarray(target)
    return np.asarray(
        ((((origin & 7) * 8 + (origin >> 3)) * 8 + (target & 7)) * 8 + (target >> 3)) * 5
        + promotion,
        dtype=np.int64,
    )


PROMO_LETTERS = ("", "b", "n", "q", "r")
FILES = "abcdefgh"


def key_to_uci(key: int) -> str:
    key, promo = divmod(int(key), 5)
    key, rt = divmod(key, 8)
    key, ft = divmod(key, 8)
    ff, rf = divmod(key, 8)
    return f"{FILES[ff]}{rf + 1}{FILES[ft]}{rt + 1}{PROMO_LETTERS[promo]}"


def key_squares(key: int) -> tuple[int, int, int]:
    """``(origin, target, promotion_code)`` of a UCI key."""
    key, promo = divmod(int(key), 5)
    key, rt = divmod(key, 8)
    key, ft = divmod(key, 8)
    ff, rf = divmod(key, 8)
    return rf * 8 + ff, rt * 8 + ft, promo
