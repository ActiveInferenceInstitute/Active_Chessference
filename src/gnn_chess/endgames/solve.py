"""Retrograde analysis: exact WDL and DTM for KQK, KRK and KPK.

Conventions (stated once, used everywhere):

* **WDL** is from White's side: ``1`` White wins, ``0`` draw. Black, with a
  lone king, can never win. Illegal positions have WDL ``-1``.
* **DTM** is the distance to mate in **plies** with optimal play by both sides
  (White minimises, Black maximises). A checkmated position (Black to move) has
  DTM 0; a White-to-move win has odd DTM, so "mate in *n* moves" is
  ``DTM = 2n - 1``. Draws and illegal positions have DTM ``-1``.
* **KPK through promotion**: a promotion to a queen or rook continues in the
  KQK or KRK table, and DTM counts plies through the promotion to mate.
  Bishop and knight promotions are draws (K+B v K, K+N v K: insufficient
  material). Capturing the lone piece is a draw (K v K).
* The fifty-move rule and repetition are ignored (pure DTM, as in classical
  DTM tablebases).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gnn_chess.endgames.geometry import HALF, RAW_SIZE, TRANSFORMS, decompose, raw_index
from gnn_chess.endgames.movegen import (
    DRAW_TERMINAL,
    EXT_KQK,
    EXT_KRK,
    INTERNAL,
    Edges,
    black_edges,
    black_in_check,
    legal_mask,
    white_edges,
)

IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

#: Symmetries valid for each material (indices into TRANSFORMS).
SYMMETRY = {"KQK": tuple(range(8)), "KRK": tuple(range(8)), "KPK": (0, 1)}
SYMMETRY_NAMES = {"KQK": "dihedral8", "KRK": "dihedral8", "KPK": "file_mirror"}


@dataclass(frozen=True)
class Table:
    """A solved endgame over the full raw index space."""

    material: str
    legal: BoolArray
    wdl: NDArray[np.int8]
    dtm: NDArray[np.int16]
    white_moves: NDArray[np.int16]  # legal-move count (both halves; -1 illegal)

    def stats(self) -> dict[str, int]:
        canon = canonical_indices(self.material, self.legal)
        out: dict[str, int] = {"canonical_positions": int(canon.size)}
        for half, name in ((0, "white"), (1, "black")):
            idx = canon[(canon >= HALF) == bool(half)]
            out[f"{name}_to_move"] = int(idx.size)
            out[f"{name}_wins"] = int((self.wdl[idx] == 1).sum())
            out[f"{name}_draws"] = int((self.wdl[idx] == 0).sum())
            out[f"{name}_max_dtm"] = int(self.dtm[idx].max())
        out["white_nonterminal"] = int((self.white_moves[canon[canon < HALF]] > 0).sum())
        out["max_white_moves"] = int(self.white_moves[canon[canon < HALF]].max())
        return out


def canonical_map(material: str) -> IntArray:
    """For every raw index, the minimum raw index over its symmetry orbit."""
    stm, wk, bk, x = decompose(np.arange(RAW_SIZE, dtype=np.int64))
    best = np.arange(RAW_SIZE, dtype=np.int64)
    for t in SYMMETRY[material][1:]:
        perm = TRANSFORMS[t]
        best = np.minimum(best, raw_index(stm, perm[wk], perm[bk], perm[x]))
    return best


def canonical_indices(material: str, legal: BoolArray) -> IntArray:
    """Sorted canonical representatives of the legal positions."""
    canon = canonical_map(material)
    idx = np.flatnonzero(legal & (canon == np.arange(RAW_SIZE)))
    return idx.astype(np.int64)


def symmetry_to_canonical(material: str, index: int) -> int:
    """The symmetry ``t`` mapping a raw index onto its canonical representative."""
    stm, wk, bk, x = index >> 18, (index >> 12) & 63, (index >> 6) & 63, index & 63
    best, best_t = index, 0
    for t in SYMMETRY[material]:
        perm = TRANSFORMS[t]
        candidate = ((stm * 64 + int(perm[wk])) * 64 + int(perm[bk])) * 64 + int(perm[x])
        if candidate < best:
            best, best_t = candidate, t
    return best_t


def solve(material: str, externals: dict[str, Table] | None = None) -> Table:
    """Retrograde analysis of one endgame (KPK needs the KQK and KRK tables)."""
    externals = externals or {}
    if material == "KPK" and not {"KQK", "KRK"} <= set(externals):
        raise ValueError("KPK needs solved KQK and KRK tables for promotions")
    legal = legal_mask(material)
    w_edges = white_edges(material, legal)
    b_edges = black_edges(material, legal)
    white_count = w_edges.counts(RAW_SIZE)
    black_count = b_edges.counts(RAW_SIZE)

    won = np.zeros(RAW_SIZE, dtype=bool)
    dtm = np.full(RAW_SIZE, -1, dtype=np.int16)
    in_check = np.concatenate([np.zeros(HALF, dtype=bool), black_in_check(material)])
    mated = legal & (np.arange(RAW_SIZE) >= HALF) & (black_count == 0) & in_check
    won[mated] = True
    dtm[mated] = 0

    # White edges: internal (to a Black-to-move position here) or external promotions.
    w_internal = w_edges.kind == INTERNAL
    wi_src, wi_dst = w_edges.src[w_internal], w_edges.dst[w_internal]
    ext_src = np.zeros(0, dtype=np.int64)
    ext_dtm = np.zeros(0, dtype=np.int64)
    if material == "KPK":
        parts_src, parts_dtm = [], []
        for kind, name in ((EXT_KQK, "KQK"), (EXT_KRK, "KRK")):
            sel = w_edges.kind == kind
            table = externals[name]
            values = table.dtm[w_edges.dst[sel]].astype(np.int64)
            winning = table.wdl[w_edges.dst[sel]] == 1
            parts_src.append(w_edges.src[sel][winning])
            parts_dtm.append(values[winning])
        ext_src = np.concatenate(parts_src)
        ext_dtm = np.concatenate(parts_dtm)

    # Black edges: a draw edge (capture) or a move to a White position that is
    # never won keeps Black from losing; count the internal successors left.
    b_internal = b_edges.kind == INTERNAL
    bi_src, bi_dst = b_edges.src[b_internal], b_edges.dst[b_internal]
    has_draw_edge = np.zeros(RAW_SIZE, dtype=bool)
    has_draw_edge[b_edges.src[b_edges.kind == DRAW_TERMINAL]] = True
    remaining = np.bincount(bi_src, minlength=RAW_SIZE).astype(np.int64)

    level = 0
    newly = mated.copy()
    idle = 0
    while idle < 2:
        level += 1
        if level % 2 == 1:  # White to move wins at odd plies
            hit = newly[wi_dst]
            candidates = np.zeros(RAW_SIZE, dtype=bool)
            candidates[wi_src[hit]] = True
            if ext_src.size:
                candidates[ext_src[ext_dtm == level - 1]] = True
            fresh = candidates & ~won
        else:  # Black loses at even plies once every reply is a White win
            hit = newly[bi_dst]
            remaining -= np.bincount(bi_src[hit], minlength=RAW_SIZE)
            fresh = (
                legal
                & (np.arange(RAW_SIZE) >= HALF)
                & (remaining == 0)
                & (black_count > 0)
                & ~has_draw_edge
                & ~won
            )
        won[fresh] = True
        dtm[fresh] = level
        newly = fresh
        pending_external = bool(ext_src.size) and bool((ext_dtm >= level).any())
        idle = 0 if (fresh.any() or pending_external) else idle + 1

    wdl = np.where(legal, won.astype(np.int8), np.int8(-1)).astype(np.int8)
    moves = np.where(legal, white_count + black_count, -1).astype(np.int16)
    return Table(material, legal, wdl, dtm, moves)


def solve_all() -> dict[str, Table]:
    kqk = solve("KQK")
    krk = solve("KRK")
    kpk = solve("KPK", {"KQK": kqk, "KRK": krk})
    return {"KQK": kqk, "KRK": krk, "KPK": kpk}


def expand(
    material: str,
    index: IntArray,
    wdl: NDArray[np.int8],
    dtm: NDArray[np.int16],
    moves: NDArray[np.int16],
) -> Table:
    """Rebuild a full raw table from canonical arrays (e.g. read from a sidecar)."""
    canon = canonical_map(material)
    position = np.searchsorted(index, canon)
    position = np.clip(position, 0, index.size - 1)
    present = index[position] == canon
    legal = legal_mask(material)
    if not np.array_equal(present & legal, legal):
        raise ValueError(f"{material}: canonical index does not cover every legal position")
    full_wdl = np.where(legal, wdl[position], np.int8(-1)).astype(np.int8)
    full_dtm = np.where(legal, dtm[position], np.int16(-1)).astype(np.int16)
    full_moves = np.where(legal, moves[position], np.int16(-1)).astype(np.int16)
    return Table(material, legal, full_wdl, full_dtm, full_moves)


def edges_for(material: str) -> tuple[Edges, Edges]:
    legal = legal_mask(material)
    return white_edges(material, legal), black_edges(material, legal)
