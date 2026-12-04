"""Exact sophisticated-inference agents for the endgame models (M2-M4).

The agent's hidden state is the canonical White-to-move position (plus the
absorbing outcomes WIN, DRAW and FORFEIT). Its transition model composes the
rules (the specialised generator) with a declared defender policy: the
tablebase-optimal defender (Black maximises DTM, prefers any draw) or the
uniform random defender. Planning is backward induction of

``G_tau(u|s) = E_{s'}[c(o(s')) + V_{tau+1}(s')]``,  ``V(s) = sum_u Q(u|s) G(u|s)``,
``Q(u|s) = softmax(-gamma G(u|s))`` over the legal moves of ``s``,

with ``c(o) = -ln softmax(C)[o]`` the expected cost of the outcome observation
at every step (state information gain excluded, as in the full-board model),
vectorised over all states with CSR arrays. Absorbing outcomes keep accruing
their cost, so a WIN reached sooner costs less: as ``gamma`` grows and the
defender model is optimal, the agent's policy is DTM-optimal.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from gnn_chess.aif.efe import log_softmax
from gnn_chess.endgames.geometry import HALF, INVERSE, RAW_SIZE, TRANSFORMS, key_squares
from gnn_chess.endgames.movegen import DRAW_TERMINAL, EXT_KQK, EXT_KRK, INTERNAL, Edges
from gnn_chess.endgames.solve import (
    Table,
    canonical_map,
    edges_for,
    symmetry_to_canonical,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
OUTCOMES = ("ongoing", "win", "draw", "forfeit")
DEFENDERS = ("tablebase_optimal", "uniform")


def defender_probabilities(table: Table, edges: Edges, policy: str) -> FloatArray:
    """Probability of each Black edge under the defender policy (edges sorted by src)."""
    if policy not in DEFENDERS:
        raise ValueError(f"unknown defender policy {policy!r}")
    counts = edges.counts(RAW_SIZE)
    if policy == "uniform":
        result: FloatArray = 1.0 / counts[edges.src]
        return result
    big = np.int64(1 << 20)
    value = np.where(
        edges.kind == DRAW_TERMINAL,
        big,
        np.where(
            table.wdl[np.maximum(edges.dst, 0)] == 1,
            table.dtm[np.maximum(edges.dst, 0)].astype(np.int64),
            big,
        ),
    )
    starts = edges.pointers(RAW_SIZE)
    nonempty = counts > 0
    best_by_src = np.zeros(RAW_SIZE, dtype=np.int64)
    best_by_src[nonempty] = np.maximum.reduceat(value, starts[:-1][nonempty])
    is_best = value == best_by_src[edges.src]
    n_best = np.bincount(edges.src[is_best], minlength=RAW_SIZE)
    probs: FloatArray = np.where(is_best, 1.0 / np.maximum(n_best[edges.src], 1), 0.0)
    return probs


@dataclass(frozen=True)
class Transitions:
    """Sparse model: rows are ``(state, legal move)`` pairs sorted by state then UCI."""

    material: str
    states: IntArray  # canonical raw indices, sorted
    row_state: IntArray
    row_key: IntArray
    state_ptr: IntArray  # rows of state s are state_ptr[s]:state_ptr[s+1]
    row_ptr: IntArray  # entries of row j are row_ptr[j]:row_ptr[j+1]
    nxt: IntArray
    prob: FloatArray

    @property
    def num_states(self) -> int:
        return int(self.states.size) + 3

    @property
    def win(self) -> int:
        return int(self.states.size)

    @property
    def draw(self) -> int:
        return int(self.states.size) + 1

    @property
    def forfeit(self) -> int:
        return int(self.states.size) + 2

    def state_of(self, canonical_raw: int) -> int:
        position = int(np.searchsorted(self.states, canonical_raw))
        if position >= self.states.size or int(self.states[position]) != canonical_raw:
            raise KeyError(f"{canonical_raw} is not a non-terminal White-to-move state")
        return position


def build_transitions(
    table: Table, defender: str, externals: dict[str, Table] | None = None
) -> Transitions:
    """Compose the rules with the defender policy into the agent's sparse ``B``."""
    material = table.material
    externals = externals or {}
    w_edges, b_edges = edges_for(material)
    canon = canonical_map(material)
    is_state = (
        table.legal
        & (np.arange(RAW_SIZE) < HALF)
        & (canon == np.arange(RAW_SIZE))
        & (table.white_moves > 0)
    )
    states = np.flatnonzero(is_state).astype(np.int64)
    n = states.size
    win, draw = n, n + 1
    rows = np.flatnonzero(is_state[w_edges.src])
    row_src = w_edges.src[rows]
    row_dst = w_edges.dst[rows]
    row_kind = w_edges.kind[rows]
    row_key = w_edges.key[rows]
    row_state = np.searchsorted(states, row_src)

    entry_row: list[IntArray] = []
    entry_next: list[IntArray] = []
    entry_prob: list[FloatArray] = []

    def emit(row_ids: IntArray, nxt: IntArray, prob: FloatArray | None = None) -> None:
        entry_row.append(row_ids)
        entry_next.append(nxt)
        entry_prob.append(np.ones(row_ids.size) if prob is None else prob)

    all_rows = np.arange(rows.size, dtype=np.int64)
    draw_rows = all_rows[row_kind == DRAW_TERMINAL]
    emit(draw_rows, np.full(draw_rows.size, draw, dtype=np.int64))
    for kind, name in ((EXT_KQK, "KQK"), (EXT_KRK, "KRK")):
        sel = all_rows[row_kind == kind]
        if sel.size:
            won = externals[name].wdl[row_dst[sel]] == 1
            emit(sel, np.where(won, win, draw).astype(np.int64))

    b_counts = b_edges.counts(RAW_SIZE)
    b_ptr = b_edges.pointers(RAW_SIZE)
    internal = all_rows[row_kind == INTERNAL]
    black = row_dst[internal]
    terminal = b_counts[black] == 0
    term_rows = internal[terminal]
    mate = table.wdl[row_dst[term_rows]] == 1  # Black to move with no move: mate or stalemate
    emit(term_rows, np.where(mate, win, draw).astype(np.int64))

    live_rows = internal[~terminal]
    live_black = row_dst[live_rows]
    counts = b_counts[live_black]
    rep_rows = np.repeat(live_rows, counts)
    offsets = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    edge_ids = np.repeat(b_ptr[live_black], counts) + offsets
    probs = defender_probabilities(table, b_edges, defender)[edge_ids]
    keep = probs > 0
    rep_rows, edge_ids, probs = rep_rows[keep], edge_ids[keep], probs[keep]
    reply_kind = b_edges.kind[edge_ids]
    white = np.where(reply_kind == INTERNAL, b_edges.dst[edge_ids], 0)
    white_canon = canon[white]
    position = np.clip(np.searchsorted(states, white_canon), 0, max(n - 1, 0))
    found = (reply_kind == INTERNAL) & (states[position] == white_canon)
    nxt = np.where(found, position, draw).astype(np.int64)  # capture or White stalemate: draw
    emit(rep_rows, nxt, probs)

    row_ids = np.concatenate(entry_row)
    order = np.argsort(row_ids, kind="stable")
    row_ids = row_ids[order]
    nxt_all = np.concatenate(entry_next)[order]
    prob_all = np.concatenate(entry_prob)[order]
    row_ptr = np.zeros(rows.size + 1, dtype=np.int64)
    np.cumsum(np.bincount(row_ids, minlength=rows.size), out=row_ptr[1:])
    state_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(row_state, minlength=n), out=state_ptr[1:])
    totals = np.add.reduceat(prob_all, row_ptr[:-1])
    if not np.allclose(totals, 1.0):
        raise RuntimeError("transition rows do not sum to one")
    return Transitions(material, states, row_state, row_key, state_ptr, row_ptr, nxt_all, prob_all)


@dataclass(frozen=True)
class Plan:
    G: FloatArray  # per row
    Q: FloatArray  # per row
    horizon: int
    gamma: float


def outcome_costs(C: FloatArray) -> FloatArray:
    """``-ln softmax(C)`` for (ongoing, win, draw, forfeit)."""
    result: FloatArray = -log_softmax(C)
    return result


def plan(trans: Transitions, C: FloatArray, *, gamma: float, horizon: int) -> Plan:
    """Backward induction over ``horizon`` steps; returns the first-step ``G`` and ``Q``."""
    cost = outcome_costs(C)
    n = trans.num_states
    state_cost = np.full(n, cost[0])
    state_cost[trans.win] = cost[1]
    state_cost[trans.draw] = cost[2]
    state_cost[trans.forfeit] = cost[3]
    starts = trans.row_ptr[:-1]
    state_starts = trans.state_ptr[:-1]
    value = np.zeros(n)
    G = np.zeros(trans.row_state.size)
    Q = np.zeros(trans.row_state.size)
    for _ in range(horizon):
        G = np.add.reduceat(trans.prob * (state_cost + value)[trans.nxt], starts)
        logits = -gamma * G
        top = np.maximum.reduceat(logits, state_starts)
        weights = np.exp(logits - top[trans.row_state])
        Q = weights / np.add.reduceat(weights, state_starts)[trans.row_state]
        new_value = np.empty(n)
        new_value[: trans.states.size] = np.add.reduceat(Q * G, state_starts)
        new_value[trans.states.size :] = (
            state_cost[trans.states.size :] + value[trans.states.size :]
        )
        value = new_value
    return Plan(G, Q, horizon, gamma)


@dataclass
class EndgameAgent:
    """Acts in real positions through the canonical frame of the plan."""

    transitions: Transitions
    plan: Plan
    _index: dict[int, int] = field(default_factory=dict, repr=False)

    def choose(self, raw: int) -> tuple[int, int, int]:
        """Best move ``(origin, target, promotion_code)`` for a White-to-move raw index."""
        material = self.transitions.material
        t = symmetry_to_canonical(material, raw)
        stm, wk, bk, x = raw >> 18, (raw >> 12) & 63, (raw >> 6) & 63, raw & 63
        perm = TRANSFORMS[t]
        canonical = ((stm * 64 + int(perm[wk])) * 64 + int(perm[bk])) * 64 + int(perm[x])
        state = self.transitions.state_of(canonical)
        lo, hi = int(self.transitions.state_ptr[state]), int(self.transitions.state_ptr[state + 1])
        g = self.plan.G[lo:hi]
        row = lo + int(np.argmin(g))  # ties: lowest slot, i.e. sorted UCI
        origin, target, promo = key_squares(int(self.transitions.row_key[row]))
        inverse = INVERSE[t]
        return int(inverse[origin]), int(inverse[target]), promo

    def evaluations(self, raw: int) -> list[tuple[int, float, float]]:
        """``(uci key in the canonical frame, G, Q)`` for every legal move."""
        material = self.transitions.material
        t = symmetry_to_canonical(material, raw)
        stm, wk, bk, x = raw >> 18, (raw >> 12) & 63, (raw >> 6) & 63, raw & 63
        perm = TRANSFORMS[t]
        canonical = ((stm * 64 + int(perm[wk])) * 64 + int(perm[bk])) * 64 + int(perm[x])
        state = self.transitions.state_of(canonical)
        lo, hi = int(self.transitions.state_ptr[state]), int(self.transitions.state_ptr[state + 1])
        return [
            (int(self.transitions.row_key[j]), float(self.plan.G[j]), float(self.plan.Q[j]))
            for j in range(lo, hi)
        ]
