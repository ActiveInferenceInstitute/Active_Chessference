"""Vectorised move generation for K+X vs K over every raw index at once.

The generator is specialised (no :class:`~gnn_chess.oracle.board.Position`
objects in the hot loops) and is checked differentially against the full rules
oracle in ``tests/test_endgames.py`` and by the family conformance check.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gnn_chess.endgames.geometry import (
    BETWEEN,
    BIT,
    HALF,
    KING_ADJ,
    KING_TARGETS,
    LINE_QUEEN,
    LINE_ROOK,
    PAWN_ATTACKS_WHITE,
    RANK,
    decompose,
    raw_index,
    uci_key,
)

#: Material name -> the extra White piece.
MATERIALS: dict[str, str] = {"KQK": "queen", "KRK": "rook", "KPK": "pawn"}

INTERNAL = 0
EXT_KQK = 1
EXT_KRK = 2
DRAW_TERMINAL = 3

IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class Edges:
    """Moves as parallel arrays, sorted by ``(src, key)``.

    ``dst`` is a raw index in this material's table when ``kind`` is
    ``INTERNAL``, a raw index in the KQK/KRK table for promotions
    (``EXT_KQK``/``EXT_KRK``), and ``-1`` for a move that ends the game in a
    draw (``DRAW_TERMINAL``: capture of the lone piece, or a bishop/knight
    promotion).
    """

    src: IntArray
    dst: IntArray
    key: IntArray
    kind: NDArray[np.int8]

    def __len__(self) -> int:
        return int(self.src.size)

    def counts(self, size: int) -> IntArray:
        return np.bincount(self.src, minlength=size).astype(np.int64)

    def pointers(self, size: int) -> IntArray:
        ptr = np.zeros(size + 1, dtype=np.int64)
        np.cumsum(self.counts(size), out=ptr[1:])
        return ptr


def _half_coordinates() -> tuple[IntArray, IntArray, IntArray]:
    _, wk, bk, x = decompose(np.arange(HALF, dtype=np.int64))
    return wk, bk, x


def _piece_attacks(material: str, x: IntArray, target: IntArray, wk: IntArray) -> BoolArray:
    """Whether White's extra piece on ``x`` attacks ``target`` with ``wk`` as the only blocker."""
    if material == "KPK":
        return np.asarray(PAWN_ATTACKS_WHITE[x, target], dtype=bool)
    line = LINE_QUEEN if material == "KQK" else LINE_ROOK
    clear = (BETWEEN[x, target] & BIT[wk]) == 0
    result: BoolArray = np.asarray(line[x, target] & clear & (target != x), dtype=bool)
    return result


def legal_mask(material: str) -> BoolArray:
    """Legal positions over the raw space (both sides to move)."""
    wk, bk, x = _half_coordinates()
    base = (wk != bk) & (wk != x) & (bk != x) & ~KING_ADJ[wk, bk]
    if material == "KPK":
        base &= (RANK[x] >= 1) & (RANK[x] <= 6)
    black_checked = _piece_attacks(material, x, bk, wk)
    return np.concatenate([base & ~black_checked, base])


def black_in_check(material: str) -> BoolArray:
    """Over the black-to-move half: is the black king attacked?"""
    wk, bk, x = _half_coordinates()
    return _piece_attacks(material, x, bk, wk)


def _sorted(
    src: list[IntArray], dst: list[IntArray], key: list[IntArray], kind: list[NDArray[np.int8]]
) -> Edges:
    s = np.concatenate(src)
    d = np.concatenate(dst)
    k = np.concatenate(key)
    t = np.concatenate(kind)
    order = np.lexsort((k, s))
    return Edges(s[order], d[order], k[order], t[order])


def white_edges(material: str, legal: BoolArray | None = None) -> Edges:
    """Every legal White move from every legal White-to-move position."""
    legal = legal_mask(material) if legal is None else legal
    wk, bk, x = _half_coordinates()
    ok = legal[:HALF]
    src_all = np.arange(HALF, dtype=np.int64)
    srcs: list[IntArray] = []
    dsts: list[IntArray] = []
    keys: list[IntArray] = []
    kinds: list[NDArray[np.int8]] = []

    def add(
        mask: BoolArray,
        dst: IntArray,
        origin: IntArray,
        target: IntArray,
        promo: int = 0,
        kind: int = INTERNAL,
    ) -> None:
        srcs.append(src_all[mask])
        dsts.append(dst[mask])
        keys.append(uci_key(origin[mask], target[mask], promo))
        kinds.append(np.full(int(mask.sum()), kind, dtype=np.int8))

    # King moves: not onto own piece or the enemy king, not adjacent to it.
    for d in range(8):
        t = KING_TARGETS[wk, d]
        valid = ok & (t >= 0)
        tt = np.where(valid, t, 0)
        valid &= (tt != x) & (tt != bk) & ~KING_ADJ[tt, bk]
        add(valid, raw_index(1, tt, bk, x), wk, tt)
    if material in ("KQK", "KRK"):
        line = LINE_QUEEN if material == "KQK" else LINE_ROOK
        occupied = BIT[wk] | BIT[bk]
        for target in range(64):
            t = np.full(HALF, target, dtype=np.int64)
            valid = ok & line[x, target] & ((BETWEEN[x, target] & occupied) == 0)
            valid &= (t != wk) & (t != bk)
            add(valid, raw_index(1, wk, bk, t), x, t)
    else:
        one = x + 8
        empty1 = (one != wk) & (one != bk)
        promotes = RANK[x] == 6
        push = ok & empty1 & ~promotes
        add(push, raw_index(1, wk, bk, one), x, one)
        two = x + 16
        double = ok & (RANK[x] == 1) & empty1 & (two != wk) & (two != bk)
        add(double, raw_index(1, wk, bk, np.where(double, two, 0)), x, two)
        promo = ok & empty1 & promotes
        landing = np.where(promo, one, 0)
        external = raw_index(1, wk, bk, landing)
        none = np.full(HALF, -1, dtype=np.int64)
        add(promo, external, x, landing, promo=3, kind=EXT_KQK)  # queen
        add(promo, external, x, landing, promo=4, kind=EXT_KRK)  # rook
        add(promo, none, x, landing, promo=1, kind=DRAW_TERMINAL)  # bishop: K+B v K
        add(promo, none, x, landing, promo=2, kind=DRAW_TERMINAL)  # knight: K+N v K
    return _sorted(srcs, dsts, keys, kinds)


def black_edges(material: str, legal: BoolArray | None = None) -> Edges:
    """Every legal Black king move from every legal Black-to-move position.

    ``src`` and ``dst`` are raw indices (``src`` in the Black half).
    """
    legal = legal_mask(material) if legal is None else legal
    wk, bk, x = _half_coordinates()
    ok = legal[HALF:]
    src_all = np.arange(HALF, dtype=np.int64) + HALF
    srcs: list[IntArray] = []
    dsts: list[IntArray] = []
    keys: list[IntArray] = []
    kinds: list[NDArray[np.int8]] = []
    for d in range(8):
        t = KING_TARGETS[bk, d]
        valid = ok & (t >= 0)
        tt = np.where(valid, t, 0)
        valid &= (tt != wk) & ~KING_ADJ[tt, wk]
        capture = valid & (tt == x)  # undefended piece (adjacency to wk excluded above)
        quiet = valid & (tt != x) & ~_piece_attacks(material, x, tt, wk)
        for mask, kind in ((quiet, INTERNAL), (capture, DRAW_TERMINAL)):
            srcs.append(src_all[mask])
            dst = raw_index(0, wk, tt, x)
            dsts.append(np.where(kind == INTERNAL, dst[mask], -1))
            keys.append(uci_key(bk[mask], tt[mask]))
            kinds.append(np.full(int(mask.sum()), kind, dtype=np.int8))
    return _sorted(srcs, dsts, keys, kinds)
