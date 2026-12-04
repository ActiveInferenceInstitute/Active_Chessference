"""E16: does each generative-model dimension's effect depend on planning depth?

E14 moves one dimension at a time around the declared horizon-2 model, so it
cannot say whether, for example, the epistemic weight matters more at greater
depth. E16 crosses planning depth with three dimensions:

* **epistemic weight** omega of the opponent-type information gain:
  horizons 1, 2, 3 x omega in {0, 1, 16}, beams 4/4;
* **evaluation-preference slope** lambda: horizons 1, 2, 3 x lambda in
  {0, 0.3, 3}, beams 4/4;
* **future-choice precision** gamma (sophistication): horizons 3 and 4 x
  gamma in {0, 16}, beams 2/2 (gamma only enters the plan from horizon 3).

Before any game, a decision check evaluates every cell's planner on a fixed
set of positions: positions from E12's games with ``gnn-h1`` to move, each
with the type belief the declared agent would hold there and the game's
history. For every non-declared setting it records how often the chosen move
differs from the declared setting's at the same depth, and whether any pair of
moves is strictly reversed in G (both differences beyond ``TIE_TOLERANCE``,
so moves whose G agree to the last bits count as ties). A setting that leaves
G unchanged ("inert") or reverses no pair ("order-preserving": it can only
break ties differently) is degenerate at that depth: the agents select their
moves deterministically, so its cell would play the declared player's games,
up to the order of moves the model values equally. Degenerate cells are not
played and take the declared player's rating; their simple effect is zero by
construction. A setting that changes no chosen move on the sample but does
reverse moves ("decision-preserving") is played, since a finite sample cannot
exclude rare changes.

Every other cell is a registered player (``gnn_chess.rating.players``) that
meets a fixed anchor set under E12's protocol; pairings already played in E12
or E14 are not replayed. Ratings are refitted jointly over E12, E14 and E16
games with E14's functions (random = 0, stratified bootstrap). The analysis
gives each cell's Elo, the simple effect of each factor at each depth, the
difference in differences between depths (the interaction contrast), the
depth gain at each setting and a two-way additive fit per factor. Requires
E12 and E14 (same mode) to have been run first.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gnn_chess.experiments import Experiment, Result, table
from gnn_chess.experiments.e14_dimensions import _interval, _r, fit_joint, play_after

ROOT = Path(__file__).resolve().parents[3]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Factor:
    """One model dimension crossed with planning depth."""

    key: str
    symbol: str
    name: str  # the setting's name in cell keys, e.g. "omega"
    axis: str
    field: str  # FullBoardParams field (or ``lambda_eval``) that the setting changes
    settings: tuple[float, ...]
    declared: float
    depths: tuple[int, ...]
    beams: int
    cells: Mapping[tuple[int, float], str]  # (horizon, setting) -> registered player
    contrasts: tuple[tuple[float, float], ...]  # (high, low) simple effects
    anchors: tuple[str, ...]
    #: Depths below the design checked only to confirm that the setting is inert there.
    premise_depths: tuple[int, ...] = ()


FACTORS: tuple[Factor, ...] = (
    Factor(
        "epistemic",
        "ω",
        "omega",
        "weight of opponent-type information gain",
        "epistemic_weight",
        (0.0, 1.0, 16.0),
        1.0,
        (1, 2, 3),
        4,
        {
            (1, 0.0): "gnn-h1-epi0",
            (1, 1.0): "gnn-h1",
            (1, 16.0): "gnn-h1-epi16",
            (2, 0.0): "gnn-noepi",
            (2, 1.0): "gnn-h2",
            (2, 16.0): "gnn-h2-epi16",
            (3, 0.0): "gnn-h3-epi0",
            (3, 1.0): "gnn-h3",
            (3, 16.0): "gnn-h3-epi16",
        },
        ((16.0, 0.0),),
        # The epistemic term concerns opponent type, so the typed opponents are anchors.
        (
            "typed-tactician",
            "typed-materialist",
            "typed-positional",
            "gnn-h1",
            "gnn-h2",
            "gnn-h3",
        ),
    ),
    Factor(
        "pragmatic",
        "λ",
        "lambda",
        "evaluation preference slope (per pawn)",
        "lambda_eval",
        (0.0, 0.3, 3.0),
        0.3,
        (1, 2, 3),
        4,
        {
            (1, 0.0): "gnn-h1-lam0",
            (1, 0.3): "gnn-h1",
            (1, 3.0): "gnn-h1-lam3",
            (2, 0.0): "gnn-h2-lam0",
            (2, 0.3): "gnn-h2",
            (2, 3.0): "gnn-h2-lam3",
            (3, 0.0): "gnn-h3-lam0",
            (3, 0.3): "gnn-h3",
            (3, 3.0): "gnn-h3-lam3",
        },
        ((3.0, 0.0), (0.3, 0.0)),
        ("typed-tactician", "gnn-h1", "gnn-h2", "gnn-h3"),
    ),
    Factor(
        "sophistication",
        "γ",
        "gamma",
        "precision over own future choices",
        "gamma",
        (0.0, 16.0),
        16.0,
        (3, 4),
        2,
        {
            (3, 0.0): "gnn-h3b2-gam0",
            (3, 16.0): "gnn-h3-b2",
            (4, 0.0): "gnn-h4-gam0",
            (4, 16.0): "gnn-h4",
        },
        ((16.0, 0.0),),
        ("gnn-h3", "gnn-h4"),
        premise_depths=(1, 2),
    ),
)
BY_KEY = {f.key: f for f in FACTORS}
#: Declared beams below the design depths (E12's h1 and h2).
PREMISE_BEAMS = 4
#: Decision-check positions: all of them at horizon 1, an evenly spread subset deeper.
CHECK_POSITIONS, CHECK_POSITIONS_DEEP = 600, 60
QUICK_CHECK_POSITIONS, QUICK_CHECK_POSITIONS_DEEP = 12, 2
CHECK_PLAYER = "gnn-h1"
WORKERS = 3
QUICK_PAIRS = (("gnn-h3-epi16", "gnn-h2"), ("gnn-h4-gam0", "gnn-h1"))
#: A Wald p-value at or above this reads as "consistent with no interaction".
ALPHA = 0.05
#: G differences at or below this (nats) are floating-point ties: two moves whose
#: evaluations differ only in the last bits are ordered by those bits at one setting
#: and by UCI at another. A strict reversal must exceed it under both settings.
TIE_TOLERANCE = 1e-9


def paths(quick: bool) -> tuple[Path, Path, Path]:
    """Games, joint bootstrap replicates and the decision-check cache."""
    base = ROOT / "output" / "tournament"
    suffix = "_quick" if quick else ""
    return (
        base / f"interaction_games{suffix}.jsonl",
        base / f"interaction_bootstrap{suffix}.json",
        base / f"interaction_checks{suffix}.json",
    )


def cell_key(depth: int, setting: float) -> str:
    return f"h{depth}-{setting:g}"


def contrast_key(high: float, low: float) -> str:
    return f"{high:g}v{low:g}"


def new_players() -> list[str]:
    """Registered E16 players (played unless the decision check finds them degenerate)."""
    from gnn_chess.rating.players import PLAYERS

    return [p.name for p in PLAYERS if p.group.startswith("gnn-depth-")]


# ------------------------------------------------------------ decision check

Item = tuple[Any, FloatArray, Counter[Any]]


def check_positions(records: Sequence[Mapping[str, Any]], player: str = CHECK_PLAYER) -> list[Item]:
    """Every position in ``records`` with ``player`` to move, with its belief and history.

    Games are replayed in schedule order. The belief is the one the declared
    full-board agent would hold there (it observes each opponent move), and
    the history counts the game's positions so far, as the agent's planner sees them.
    """
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.gnn.binding import bind_full_board
    from gnn_chess.models import load
    from gnn_chess.oracle.board import Move, transposition_key
    from gnn_chess.oracle.game import Game
    from gnn_chess.rating.openings import openings

    declared = bind_full_board(load("full_board_m5"))
    suite = openings()
    items: list[Item] = []
    for r in sorted(records, key=lambda r: int(r["index"])):
        if player not in (r["white"], r["black"]):
            continue
        side = 0 if r["white"] == player else 1
        game = Game.from_position(suite[int(r["opening"])].position)
        agent = GNNChessAgent(params=declared)
        for uci in r["moves"]:
            before = game.position
            if game.turn == side:
                history = Counter(transposition_key(p) for p in game.positions)
                items.append((before, agent.belief.copy(), history))
            move = Move.from_uci(uci)
            game.push(move)
            if game.turn == side:  # the opponent just moved
                agent.observe(before, move)
    return items


def spread(total: int, count: int) -> list[int]:
    """``count`` indices spread evenly over ``range(total)`` (all of them if fewer)."""
    if total <= count:
        return list(range(total))
    return sorted(set(np.rint(np.linspace(0, total - 1, count)).astype(int).tolist()))


def _config(depth: int, beams: int, field: str | None = None, value: float | None = None) -> str:
    base = f"h{depth}b{beams}"
    return base if field is None else f"{base}:{field}={value:g}"


def check_plan() -> list[tuple[Factor, int, int, bool]]:
    """``(factor, depth, beams, in_design)`` for every decision check."""
    plan = []
    for f in FACTORS:
        plan += [(f, d, PREMISE_BEAMS, False) for d in f.premise_depths]
        plan += [(f, d, f.beams, True) for d in f.depths]
    return plan


Plan = Sequence[tuple[Factor, int, int, bool]]


def _configs(plan: Plan) -> dict[str, tuple[int, int, str | None, float | None]]:
    out: dict[str, tuple[int, int, str | None, float | None]] = {}
    for f, d, b, _ in plan:
        out[_config(d, b)] = (d, b, None, None)
        for s in f.settings:
            if s != f.declared:
                out[_config(d, b, f.field, s)] = (d, b, f.field, s)
    return out


def _params(depth: int, beams: int, field: str | None, value: float | None) -> Any:
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.rating.players import _declared_variant

    overrides = {} if field is None else {field: value}
    agent = _declared_variant(depth, beams, beams, **overrides)(0)
    assert isinstance(agent, GNNChessAgent)
    return agent.params


_STATE: dict[str, Any] = {}


def _evaluate(task: tuple[int, str]) -> tuple[int, str, list[str], list[float]]:
    """Moves at one check position in the planner's order (G, then UCI) with their G."""
    i, config = task
    position, belief, history = _STATE["items"][i]
    evaluations = _STATE["planners"][config].evaluate(position, belief, history=history)
    return i, config, [e.move.uci() for e in evaluations], [float(e.G) for e in evaluations]


def _digest(items: Sequence[Item]) -> str:
    from gnn_chess.oracle.board import to_fen

    h = hashlib.sha256()
    for position, belief, history in items:
        h.update(to_fen(position).encode())
        h.update(np.asarray(belief, dtype=np.float64).tobytes())
        h.update(repr(sorted(history.items())).encode())
    return h.hexdigest()


def decision_checks(
    items: Sequence[Item],
    count: int,
    deep: int,
    workers: int,
    cache: Path | None = None,
    plan: Plan | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the decision checks of ``plan`` (default: all); ``(checks, provenance)``.

    ``count`` positions spread over ``items`` are checked at horizon 1 and
    ``deep`` of them (spread again) at greater depths. Cache reuse requires
    the same positions and decision plan, including each check's role in
    the design.
    """
    from gnn_chess.aif.planner import Planner

    plan = check_plan() if plan is None else plan
    chosen = [items[i] for i in spread(len(items), count)]
    deep_index = spread(len(chosen), deep)
    configs = _configs(plan)
    spec = {
        "positions_sha256": _digest(chosen),
        "positions": len(chosen),
        "deep_positions": len(deep_index),
        "configs": sorted(configs),
        "plan": [
            {
                "factor": factor.key,
                "field": factor.field,
                "settings": list(factor.settings),
                "declared": factor.declared,
                "depth": depth,
                "beams": beams,
                "in_design": in_design,
            }
            for factor, depth, beams, in_design in plan
        ],
        "tie_tolerance": TIE_TOLERANCE,
    }
    if cache is not None and cache.is_file():
        stored = json.loads(cache.read_text(encoding="utf-8"))
        if stored.get("spec") == spec:
            return stored["checks"], {**stored["provenance"], "cached": True}
    tasks = [
        (i, name)
        for name, (d, _, _, _) in sorted(configs.items())
        for i in (range(len(chosen)) if d == 1 else deep_index)
    ]
    _STATE["items"] = chosen
    _STATE["planners"] = {name: Planner(_params(*cfg)) for name, cfg in configs.items()}
    start = time.perf_counter()
    found: dict[tuple[int, str], tuple[list[str], list[float]]] = {}
    try:
        if workers <= 1:
            results = map(_evaluate, tasks)
            for i, name, order, g in results:
                found[(i, name)] = (order, g)
        else:
            with mp.get_context("fork").Pool(workers) as pool:
                for i, name, order, g in pool.imap_unordered(_evaluate, tasks, chunksize=4):
                    found[(i, name)] = (order, g)
    finally:
        _STATE.clear()
    seconds = time.perf_counter() - start
    checks: list[dict[str, Any]] = []
    for f, d, b, in_design in plan:
        indices = list(range(len(chosen))) if d == 1 else deep_index
        reference = _config(d, b)
        for s in f.settings:
            if s == f.declared:
                continue
            name = _config(d, b, f.field, s)
            changed = reversed_ = ties = 0
            max_dg = 0.0
            for i in indices:
                ref_order, ref_g = found[(i, reference)]
                order, g = found[(i, name)]
                ref_by_move = dict(zip(ref_order, ref_g, strict=True))
                by_move = dict(zip(order, g, strict=True))
                a = np.array(ref_g)
                x = np.array([by_move[m] for m in ref_order])
                max_dg = max(max_dg, float(np.max(np.abs(x - a))))
                # A strict reversal: some pair ordered one way beyond the tolerance under
                # the declared setting and the other way beyond it under this one.
                da, dx = a[:, None] - a[None, :], x[:, None] - x[None, :]
                reversed_ += bool(np.any((da > TIE_TOLERANCE) & (dx < -TIE_TOLERANCE)))
                if order[0] != ref_order[0]:
                    changed += 1
                    gap = abs(ref_by_move[order[0]] - ref_by_move[ref_order[0]])
                    ties += gap <= TIE_TOLERANCE
            if max_dg == 0.0:
                status = "inert"
            elif reversed_ == 0:
                status = "order-preserving"
            elif changed == 0:
                status = "decision-preserving"
            else:
                status = "active"
            checks.append(
                {
                    "key": f"{f.key}-h{d}-{s:g}",
                    "factor": f.key,
                    "depth": d,
                    "beams": b,
                    "setting": s,
                    "declared": f.declared,
                    "in_design": in_design,
                    "positions": len(indices),
                    "decisions_changed": int(changed),
                    "share_changed": _r(changed / max(len(indices), 1), 4),
                    "tie_breaks": int(ties),
                    "orders_reversed": int(reversed_),
                    "max_abs_delta_g": float(f"{max_dg:.6g}"),
                    "status": status,
                    "degenerate": status in ("inert", "order-preserving"),
                }
            )
    provenance = {
        "source": f"E12 games, positions with {CHECK_PLAYER} to move",
        "available_positions": len(items),
        "positions": len(chosen),
        "deep_positions": len(deep_index),
        "evaluations": len(tasks),
        "seconds": round(seconds, 1),
        "workers": workers,
        "cached": False,
    }
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps({"spec": spec, "checks": checks, "provenance": provenance}, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
    return checks, provenance


def degenerate_cells(checks: Sequence[Mapping[str, Any]]) -> set[tuple[str, int, float]]:
    """``(factor, depth, setting)`` of every design cell the check finds degenerate."""
    return {
        (str(c["factor"]), int(c["depth"]), float(c["setting"]))
        for c in checks
        if c["degenerate"] and c["in_design"]
    }


def pairings(
    degenerate: set[tuple[str, int, float]], played: set[frozenset[str]]
) -> list[tuple[str, str]]:
    """Each played cell against its factor's anchors, skipping pairings already played."""
    pairs: list[tuple[str, str]] = []
    seen = set(played)
    for f in FACTORS:
        for (d, s), player in f.cells.items():
            if (f.key, d, s) in degenerate:
                continue
            for anchor in f.anchors:
                pair = frozenset((player, anchor))
                if anchor != player and pair not in seen:
                    seen.add(pair)
                    pairs.append((player, anchor))
    return pairs


# ------------------------------------------------------------------ analysis


def _reading(interval: Sequence[float], positive: str, negative: str, null: str) -> str:
    low, high = interval
    if low <= 0.0 <= high:
        return null
    return positive if low > 0 else negative


def chi2_sf(x: float, df: int) -> float:
    """Upper tail of the chi-square distribution with integer ``df`` (closed form)."""
    if df < 1:
        raise ValueError("df must be a positive integer")
    if x <= 0:
        return 1.0
    if df % 2 == 0:
        term = total = math.exp(-x / 2)
        for k in range(1, df // 2):
            term *= (x / 2) / k
            total += term
        return min(1.0, total)
    total = math.erfc(math.sqrt(x / 2))
    term = math.sqrt(2 * x / math.pi) * math.exp(-x / 2)
    for k in range(1, (df - 1) // 2 + 1):
        total += term
        term *= x / (2 * k + 1)
    return min(1.0, total)


MAIN_READINGS = (
    "above the grand mean",
    "below the grand mean",
    "consistent with no main effect (interval includes zero)",
)
RESIDUAL_READINGS = (
    "above the additive prediction",
    "below the additive prediction",
    "consistent with the additive prediction (interval includes zero)",
)


def _part(index: int, value: float, draws: FloatArray, readings: tuple[str, str, str]) -> Result:
    interval = _interval(draws)
    return {
        "index": index,
        "effect": _r(float(value)),
        "interval": interval,
        "reading": _reading(interval, *readings),
    }


def additive_fit(y: FloatArray, replicates: FloatArray) -> dict[str, Any]:
    """Two-way additive fit of a depth x setting table of ratings.

    ``y`` is the table of point ratings (depths x settings) and ``replicates``
    the bootstrap tables (replicates x depths x settings). The table is
    decomposed as ``y = m + a_depth + b_setting + r``; ``r`` is the interaction.
    Sums of squares about the grand mean give each part's share of the
    between-cell variance. The share is non-negative by construction and rating
    noise alone gives a positive share, so the fit also reports the share that
    noise would give under additivity (``tr(M S) / SS``, with ``M`` the
    projection onto interactions and ``S`` the bootstrap covariance of the
    cells) and a Wald test of ``r = 0`` with that covariance.
    """
    n_d, n_s = y.shape

    def parts(t: FloatArray) -> tuple[FloatArray, ...]:
        m = t.mean(axis=(-2, -1), keepdims=True)
        a = t.mean(axis=-1, keepdims=True) - m
        b = t.mean(axis=-2, keepdims=True) - m
        r = t - m - a - b
        return m, a, b, r

    def shares(t: FloatArray) -> tuple[FloatArray, ...]:
        m, a, b, r = parts(t)
        ss = ((t - m) ** 2).sum(axis=(-2, -1))
        ss_d = n_s * (a**2).sum(axis=(-2, -1))
        ss_s = n_d * (b**2).sum(axis=(-2, -1))
        ss_r = (r**2).sum(axis=(-2, -1))
        safe = np.maximum(ss, 1e-12)
        return ss, ss_d / safe, ss_s / safe, ss_r / safe

    m, a, b, r = parts(y)
    mb, ab, bb, rb = parts(replicates)
    ss, share_d, share_s, share_r = shares(y)
    _, _, _, share_rb = shares(replicates)
    # Projection onto the interaction space of an n_d x n_s table (row-major cells).
    rows = np.kron(np.eye(n_d), np.ones((1, n_s))).T
    cols = np.kron(np.ones((1, n_d)), np.eye(n_s)).T
    design = np.hstack([np.ones((n_d * n_s, 1)), rows, cols])
    proj = np.eye(n_d * n_s) - design @ np.linalg.pinv(design)
    cov = np.cov(replicates.reshape(len(replicates), -1), rowvar=False)
    noise_ss = float(np.trace(proj @ cov))
    resid = proj @ y.reshape(-1)
    values, vectors = np.linalg.eigh(proj @ cov @ proj)
    keep = values > 1e-9 * max(float(values.max()), 1e-12)
    wald = float((((vectors[:, keep].T @ resid) ** 2) / values[keep]).sum())
    df = int(keep.sum())
    p = chi2_sf(wald, df) if df else 1.0
    share = float(share_r)
    share_low, share_high = np.percentile(share_rb, [2.5, 97.5])
    noise_share = noise_ss / max(float(ss), 1e-12)
    reading = (
        f"consistent with no interaction (Wald p = {p:.2f})"
        if p >= ALPHA
        else f"interaction detected (Wald p = {p:.3f})"
    )
    return {
        "grand_mean": _r(float(m.squeeze())),
        "grand_mean_interval": _interval(mb.reshape(-1)),
        "depth_effects": [_part(k, a[k, 0], ab[:, k, 0], MAIN_READINGS) for k in range(n_d)],
        "setting_effects": [_part(k, b[0, k], bb[:, 0, k], MAIN_READINGS) for k in range(n_s)],
        "residuals": [
            [_part(j, r[i, j], rb[:, i, j], RESIDUAL_READINGS) for j in range(n_s)]
            for i in range(n_d)
        ],
        "ss_between": _r(float(ss)),
        "depth_share": _r(float(share_d), 3),
        "setting_share": _r(float(share_s), 3),
        "interaction_share": _r(share, 3),
        "interaction_share_interval": [_r(share_low, 3), _r(share_high, 3)],
        "noise_interaction_share": _r(noise_share, 3),
        "wald": _r(wald, 2),
        "df": df,
        "p_value": _r(p, 3),
        "reading": reading,
    }


def analyse_factor(
    f: Factor,
    point: Mapping[str, Mapping[str, Any]],
    boot: Mapping[str, FloatArray],
    compute: Mapping[str, Mapping[str, Any]],
    degenerate: set[tuple[str, int, float]],
    sources: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Cells, simple effects, interaction contrasts, depth gains and the additive fit."""
    sources = sources or {}
    rated: dict[tuple[int, float], str] = {}
    for (d, s), player in f.cells.items():
        rated[(d, s)] = f.cells[(d, f.declared)] if (f.key, d, s) in degenerate else player

    def has(d: int, s: float) -> bool:
        return rated[(d, s)] in point and rated[(d, s)] in boot

    def elo(d: int, s: float) -> float:
        return float(point[rated[(d, s)]]["elo"])

    def draws(d: int, s: float) -> FloatArray:
        return np.asarray(boot[rated[(d, s)]], dtype=np.float64)

    cells = []
    for d in f.depths:
        for s in f.settings:
            name, used = f.cells[(d, s)], rated[(d, s)]
            entry: dict[str, Any] = {
                "key": cell_key(d, s),
                "depth": d,
                "setting": s,
                "player": name,
                "rated_as": used,
                "declared": s == f.declared,
            }
            if (f.key, d, s) in degenerate:
                entry["status"] = "degenerate"
            elif has(d, s):
                entry["status"] = "rated"
                entry["source"] = sources.get(name)
            else:
                entry["status"] = "not played"
            if has(d, s):
                p = point[used]
                entry.update({k: p[k] for k in ("elo", "low", "high", "games")})
                if used in compute:
                    entry["evaluations_per_move"] = compute[used]["evaluations_per_move"]
                    entry["seconds_per_move"] = compute[used]["seconds_per_move"]
            cells.append(entry)

    sym = f.symbol
    simple = []
    for d in f.depths:
        for hi, lo in f.contrasts:
            if not (has(d, hi) and has(d, lo)):
                continue
            structural = rated[(d, hi)] == rated[(d, lo)]
            diff = draws(d, hi) - draws(d, lo)
            interval = [0.0, 0.0] if structural else _interval(diff)
            simple.append(
                {
                    "key": f"h{d}-{contrast_key(hi, lo)}",
                    "depth": d,
                    "high": hi,
                    "low": lo,
                    "from": rated[(d, lo)],
                    "to": rated[(d, hi)],
                    "estimate": _r(elo(d, hi) - elo(d, lo)),
                    "interval": interval,
                    "p_positive": None if structural else _r(float(np.mean(diff > 0)), 3),
                    "structural_zero": structural,
                    "reading": (
                        "zero by construction: the setting leaves every decision unchanged "
                        "at this depth (decision check)"
                        if structural
                        else _reading(
                            interval,
                            f"{sym} = {hi:g} is stronger than {sym} = {lo:g} at h{d}",
                            f"{sym} = {hi:g} is weaker than {sym} = {lo:g} at h{d}",
                            "consistent with no effect (interval includes zero)",
                        )
                    ),
                }
            )

    pairs = [(f.depths[i], f.depths[i + 1]) for i in range(len(f.depths) - 1)]
    if len(f.depths) > 2:
        pairs.append((f.depths[0], f.depths[-1]))
    interactions = []
    for hi, lo in f.contrasts:
        for d1, d2 in pairs:
            if not all(has(d, s) for d in (d1, d2) for s in (hi, lo)):
                continue
            diff = (draws(d2, hi) - draws(d2, lo)) - (draws(d1, hi) - draws(d1, lo))
            estimate = (elo(d2, hi) - elo(d2, lo)) - (elo(d1, hi) - elo(d1, lo))
            interval = _interval(diff)
            effect = f"the {sym} {hi:g} − {lo:g} effect"
            interactions.append(
                {
                    "key": f"{contrast_key(hi, lo)}-h{d2}vh{d1}",
                    "high": hi,
                    "low": lo,
                    "shallow": d1,
                    "deep": d2,
                    "adjacent": d2 == d1 + 1,
                    "estimate": _r(estimate),
                    "interval": interval,
                    "p_positive": _r(float(np.mean(diff > 0)), 3),
                    "reading": _reading(
                        interval,
                        f"{effect} is larger at h{d2} than at h{d1}",
                        f"{effect} is smaller at h{d2} than at h{d1}",
                        "consistent with no interaction (interval includes zero)",
                    ),
                }
            )

    gains = []
    for s in f.settings:
        for d1, d2 in pairs[: len(f.depths) - 1]:
            if not (has(d1, s) and has(d2, s)):
                continue
            diff = draws(d2, s) - draws(d1, s)
            interval = _interval(diff)
            gains.append(
                {
                    "key": f"{s:g}-h{d2}vh{d1}",
                    "setting": s,
                    "shallow": d1,
                    "deep": d2,
                    "from": rated[(d1, s)],
                    "to": rated[(d2, s)],
                    "estimate": _r(elo(d2, s) - elo(d1, s)),
                    "interval": interval,
                    "p_positive": _r(float(np.mean(diff > 0)), 3),
                    "reading": _reading(
                        interval,
                        f"h{d2} is stronger than h{d1} at {sym} = {s:g}",
                        f"h{d2} is weaker than h{d1} at {sym} = {s:g}",
                        "consistent with no depth gain (interval includes zero)",
                    ),
                }
            )

    additive: dict[str, Any] | None = None
    if all(has(d, s) for d in f.depths for s in f.settings):
        y = np.array([[elo(d, s) for s in f.settings] for d in f.depths])
        reps = np.stack([np.stack([draws(d, s) for s in f.settings], -1) for d in f.depths], 1)
        additive = additive_fit(y, reps)
        for k, d in enumerate(f.depths):
            additive["depth_effects"][k] |= {"key": f"h{d}", "depth": d}
        for k, s in enumerate(f.settings):
            additive["setting_effects"][k] |= {"key": f"{s:g}", "setting": s}
        residuals = additive.pop("residuals")
        for cell in cells:
            i, j = f.depths.index(cell["depth"]), f.settings.index(cell["setting"])
            cell["residual"] = residuals[i][j]["effect"]
            cell["residual_interval"] = residuals[i][j]["interval"]
            cell["residual_reading"] = residuals[i][j]["reading"]

    return {
        "symbol": sym,
        "axis": f.axis,
        "setting_name": f.name,
        "settings": list(f.settings),
        "declared": f.declared,
        "depths": list(f.depths),
        "beams": f.beams,
        "anchors": list(f.anchors),
        "cells": cells,
        "simple_effects": simple,
        "interactions": interactions,
        "depth_gains": gains,
        "additive": additive,
    }


def analyse(
    point: Mapping[str, Mapping[str, Any]],
    boot: Mapping[str, FloatArray],
    compute: Mapping[str, Mapping[str, Any]],
    degenerate: set[tuple[str, int, float]],
    sources: Mapping[str, str] | None = None,
) -> Result:
    factors = {f.key: analyse_factor(f, point, boot, compute, degenerate, sources) for f in FACTORS}
    soph = factors["sophistication"]
    effects = {e["depth"]: e for e in soph["simple_effects"]}
    penalty: dict[str, Any] = {
        f"h{d}": {
            k: effects[d][k]
            for k in ("from", "to", "estimate", "interval", "p_positive", "reading")
        }
        for d in (3, 4)
        if d in effects
    }
    did = [c for c in soph["interactions"] if c["shallow"] == 3 and c["deep"] == 4]
    if did:
        penalty["h4_minus_h3"] = {
            k: did[0][k] for k in ("estimate", "interval", "p_positive", "reading")
        }
    return {"factors": factors, "gamma_penalty": penalty}


# ----------------------------------------------------------------------- run


def run(quick: bool) -> Result:
    from gnn_chess.experiments.e12_tournament import paths as e12_paths
    from gnn_chess.experiments.e14_dimensions import paths as e14_paths
    from gnn_chess.rating.tournament import PLY_CAP, read_jsonl, schedule

    e12_path, _ = e12_paths(quick)
    e14_path, _ = e14_paths(quick)
    for name, path in (("E12", e12_path), ("E14", e14_path)):
        if not path.exists():
            raise RuntimeError(f"E16 needs {name}'s games ({path}); run {name} first")
    e12, e14 = read_jsonl(e12_path), read_jsonl(e14_path)
    base = e12 + e14
    games_path, boot_path, check_path = paths(quick)
    if quick:
        count, deep, workers, samples = QUICK_CHECK_POSITIONS, QUICK_CHECK_POSITIONS_DEEP, 2, 50
    else:
        count, deep, workers, samples = CHECK_POSITIONS, CHECK_POSITIONS_DEEP, WORKERS, 1000

    items = check_positions(e12)
    checks, check_provenance = decision_checks(items, count, deep, workers, check_path)
    degenerate = degenerate_cells(checks)
    played = {frozenset((str(r["white"]), str(r["black"]))) for r in base}
    if quick:
        skip = {BY_KEY[k].cells[(d, s)] for k, d, s in degenerate}
        pairs = [p for p in QUICK_PAIRS if p[0] not in skip and frozenset(p) not in played]
        specs = schedule(pairs, opening_indices=[0], ply_cap=12)
    else:
        pairs = pairings(degenerate, played)
        specs = schedule(pairs)
    records, wall, resumed = play_after(specs, base, games_path, workers)
    joint = base + records
    summary, point, boot, compute = fit_joint(joint, samples, boot_path)
    players = list(boot)
    sources: dict[str, str] = {}
    for label, games in (("E12", e12), ("E14", e14), ("E16", records)):
        for r in games:
            for side in ("white", "black"):
                sources.setdefault(str(r[side]), label)
    degenerate_keys = sorted(f"{k}-{cell_key(d, s)}" for k, d, s in degenerate)
    return {
        "protocol": {
            "factors": {
                f.key: {
                    "axis": f.axis,
                    "symbol": f.symbol,
                    "settings": list(f.settings),
                    "declared": f.declared,
                    "depths": list(f.depths),
                    "beams": f.beams,
                    "contrasts": [contrast_key(hi, lo) for hi, lo in f.contrasts],
                    "anchors": list(f.anchors),
                }
                for f in FACTORS
            },
            # Cells that played: registered E16 players, and E12/E14 cells whose anchor
            # sets were completed.
            "new_players": [p for p in new_players() if p in {a for a, _ in pairs}],
            "completed_players": sorted({a for a, _ in pairs} - set(new_players())),
            "registered_players": new_players(),
            "pairing_list": [list(p) for p in pairs],
            "pairings": len(pairs),
            "games": len(records),
            "e12_games": len(e12),
            "e14_games": len(e14),
            "joint_games": len(joint),
            "ply_cap": specs[0].ply_cap if specs else PLY_CAP,
            "workers": workers,
            "bootstrap_samples": samples,
            "check_positions": check_provenance["positions"],
            "check_positions_deep": check_provenance["deep_positions"],
            "check_available_positions": check_provenance["available_positions"],
        },
        "wall_seconds": round(wall, 1),
        # Wall time covers only the last launch of a resumed run; move time does not.
        "move_seconds_total": round(
            sum(float(r["compute"][s]["seconds"]) for r in records for s in ("white", "black")), 1
        ),
        "resumed_games": resumed,
        "adjudicated_games": sum(1 for r in records if r["adjudicated"]),
        "games_file": str(games_path.relative_to(ROOT)),
        "bootstrap_file": str(boot_path.relative_to(ROOT)),
        "check_file": str(check_path.relative_to(ROOT)),
        "check": check_provenance,
        "decision_checks": checks,
        "degenerate_cells": degenerate_keys,
        "joint_ratings": summary["ratings"],
        "compute": {p: compute[p] for p in players},
        **analyse(point, boot, compute, degenerate, sources),
    }


# -------------------------------------------------------------------- render


def _iv(interval: Sequence[float]) -> str:
    return f"[{interval[0]}, {interval[1]}]"


def _show(cell: Mapping[str, Any]) -> str:
    if "elo" not in cell:
        return "not played"
    text = f"{cell['elo']} [{cell['low']}, {cell['high']}]"
    return text + (f" (= {cell['rated_as']})" if cell["status"] == "degenerate" else "")


def render(result: Result) -> list[str]:
    p = result["protocol"]
    check = result["check"]
    lines = [
        f"{p['games']} new games over {p['pairings']} pairings, fitted jointly with E12 and E14 "
        f"({p['joint_games']} games); anchor random = 0, {p['bootstrap_samples']} stratified "
        f"bootstrap replicates; {result['adjudicated_games']} new games adjudicated. Move time "
        f"{result.get('move_seconds_total', '—')} s summed over both sides of the new games; "
        f"wall time {result.get('wall_seconds', '—')} s in the last launch "
        f"({result.get('resumed_games', 0)} games resumed from the checkpoint).",
        "",
        f"**Decision check** ({check['source']}; {check['positions']} positions at horizon 1, "
        f"{check['deep_positions']} deeper; each setting against the declared one at the same "
        "depth). Degenerate cells (G unchanged, or no pair of moves strictly reversed: differences "
        f"of at most {TIE_TOLERANCE:g} nats are floating-point ties) are not played and take the "
        "declared player's rating.",
        "",
    ]
    lines += table(
        [
            "Factor",
            "Horizon",
            "Setting",
            "Positions",
            "Choices changed",
            "of which ties",
            "Orders reversed",
            "Status",
        ],
        [
            [
                c["factor"],
                c["depth"],
                f"{c['setting']:g} (declared {c['declared']:g})",
                c["positions"],
                c["decisions_changed"],
                c["tie_breaks"],
                c["orders_reversed"],
                c["status"] + ("" if c["in_design"] else " (premise)"),
            ]
            for c in result["decision_checks"]
        ],
        "lrlrrrrl",
    )
    for key, f in result["factors"].items():
        sym = f["symbol"]
        lines += [
            "",
            f"**{key.capitalize()}** ({sym}: {f['axis']}; beams {f['beams']}/"
            f"{f['beams']}; anchors {', '.join(f['anchors'])}):",
            "",
        ]
        by = {(c["depth"], c["setting"]): c for c in f["cells"]}
        lines += table(
            ["Horizon", *[f"{sym} = {s:g}" for s in f["settings"]]],
            [[f"h{d}", *[_show(by[(d, s)]) for s in f["settings"]]] for d in f["depths"]],
            "l" + "r" * len(f["settings"]),
        )
        if f["simple_effects"]:
            lines += [
                "",
                "Simple effects: "
                + "; ".join(
                    f"h{e['depth']} {sym} {e['high']:g} − {e['low']:g}: {e['estimate']} "
                    f"{_iv(e['interval'])}"
                    + (f", P(> 0) {e['p_positive']}" if e["p_positive"] is not None else "")
                    + f" ({e['reading']})"
                    for e in f["simple_effects"]
                )
                + ".",
            ]
        if f["interactions"]:
            lines += [
                "",
                "Interaction contrasts (difference in differences): "
                + "; ".join(
                    f"{sym} {c['high']:g} − {c['low']:g}, h{c['deep']} vs h{c['shallow']}: "
                    f"{c['estimate']} {_iv(c['interval'])}, P(> 0) {c['p_positive']} "
                    f"({c['reading']})"
                    for c in f["interactions"]
                )
                + ".",
            ]
        if f["depth_gains"]:
            lines += [
                "",
                "Depth gains: "
                + "; ".join(
                    f"{sym} = {g['setting']:g}, h{g['shallow']} → h{g['deep']}: {g['estimate']} "
                    f"{_iv(g['interval'])}, P(> 0) {g['p_positive']}"
                    for g in f["depth_gains"]
                )
                + ".",
            ]
        a = f["additive"]
        if a is not None:
            lines += [
                "",
                f"Additive fit: depth explains {a['depth_share']:.0%} and {sym} "
                f"{a['setting_share']:.0%} of the between-cell sum of squares; the interaction "
                f"{a['interaction_share']:.0%} [{a['interaction_share_interval'][0]:.0%}, "
                f"{a['interaction_share_interval'][1]:.0%}] (rating noise alone would give about "
                f"{a['noise_interaction_share']:.0%}); Wald {a['wald']} on {a['df']} df, "
                f"p = {a['p_value']}: {a['reading']}.",
            ]
    g = result["gamma_penalty"]
    if g:
        parts = [
            f"{k.replace('_minus_', ' − ')}: {v['estimate']} {_iv(v['interval'])} ({v['reading']})"
            for k, v in g.items()
        ]
        lines += ["", "Cost of γ = 0 (Elo at γ = 16 minus γ = 0, beams 2/2): " + "; ".join(parts)]
        lines[-1] += "."
    return lines


EXPERIMENT = Experiment(
    "E16", "Interactions of model dimensions with planning depth", run, render, order=16
)
