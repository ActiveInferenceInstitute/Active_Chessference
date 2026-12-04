"""E17: does probing pay off when the opponent's types are hard to tell apart?

E6 found that the opponent-type information gain changes about 3% of the
horizon-2 agent's choices and leaves identification speed unchanged against
the declared synthetic types, whose replies are informative whatever the agent
plays. E17 makes the types harder to distinguish and asks whether weighting the
information gain (``epistemic_weight``, omega) then buys faster identification,
and whether faster identification buys score.

* **Distinguishability axis.** Each positive-precision type's feature weights
  are shrunk toward their mean, ``W_k(s) = (1 - s) W_k + s mean_j W_j``, for
  ``s`` in {0 (declared), 0.5, 0.8, 0.95}; precisions stay as declared
  (:meth:`~gnn_chess.aif.opponent.OpponentTypes.shrunk`). Distinguishability
  is also measured directly: Jensen-Shannon divergences and the mutual
  information between type and reply over a fixed set of positions, and the
  probing headroom (how much more a reply can reveal after the most
  informative move than after an average one).
* **Matched model.** At each ``s`` the agent's declared types and the sampler
  that generates the replies are the same shrunk types, so this tests the
  value of information under a correct model, not misspecification.
* **Agents and games.** Horizon 2 (declared planner) with omega in
  {0, 1, 4, 16}; each plays each true type from every opening of
  :mod:`gnn_chess.rating.openings` with both colours, with E12's ply cap and
  adjudication. Seeds derive from (s, true type, opening, colour, replicate)
  and are shared across omega, so the omega arms are paired: their games are
  identical until the agent's choices differ.
* **Measures per game.** The truth's posterior after each opponent move, the
  stable identification move (as in E6, scored over a fixed window), the
  decisions where omega changed the choice relative to omega = 0 on the same
  position (exact at horizon 2, where the pragmatic terms of G are
  independent of omega), the pragmatic cost paid, the information bought,
  and the score.
* **Analyses.** Per (s, omega) means; the probing benefit (omega minus 0) at
  each s; the slope of the benefit against s; bootstrap intervals over
  paired games stratified by (s, true type).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from gnn_chess.experiments import Experiment, Result, table

if TYPE_CHECKING:
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.rating.tournament import GameSpec

ROOT = Path(__file__).resolve().parents[3]
#: True types the agents meet (the uniform mover is left out; see docs/probing.md).
TRUE_TYPES: tuple[str, ...] = ("materialist", "positional", "tactician")
#: Opponent moves over which the stable identification move is scored.
WINDOW = 20
#: Opponent moves after which the truth's posterior is reported.
CHECKPOINTS: tuple[int, ...] = (5, 10)
#: Plies after the opening from which a decision counts as late (E6 played 30-ply games).
LATE_PLY = 30
#: Full run: replicates per (s, true type, opening, colour); each covers every omega.
REPLICATES = 2
WORKERS = 2
#: Measures whose benefit (omega minus omega = 0, signed so that positive is better).
MEASURES: dict[str, dict[str, Any]] = {
    "identification": {
        "label": "stable identification",
        "unit": "opponent moves sooner",
        "metric": "identification",
        "sign": -1.0,
        "digits": 2,
    },
    "posterior_5": {
        "label": "truth's posterior after 5 opponent moves",
        "unit": "probability",
        "metric": "posterior_5",
        "sign": 1.0,
        "digits": 3,
    },
    "posterior_10": {
        "label": "truth's posterior after 10 opponent moves",
        "unit": "probability",
        "metric": "posterior_10",
        "sign": 1.0,
        "digits": 3,
    },
    "log_posterior_10": {
        "label": "log posterior of the truth after 10 opponent moves",
        "unit": "nats",
        "metric": "log_posterior_10",
        "sign": 1.0,
        "digits": 3,
    },
    "score": {
        "label": "score",
        "unit": "points per game",
        "metric": "score",
        "sign": 1.0,
        "digits": 3,
    },
    "plies_saved": {
        "label": "game length",
        "unit": "plies shorter",
        "metric": "plies",
        "sign": -1.0,
        "digits": 1,
    },
}


# ------------------------------------------------------------------ helpers


def _r(x: float, digits: int = 3) -> float:
    return round(float(x), digits) + 0.0


def _key(s: float, weight: float | None = None) -> str:
    return f"s{s:g}" if weight is None else f"s{s:g}_w{weight:g}"


def _cell_seed(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, ("E17", *parts))).encode()).digest()
    return int.from_bytes(digest[:4], "big")


def paths(quick: bool) -> Path:
    suffix = "_quick" if quick else ""
    return ROOT / "output" / "tournament" / f"probing_games{suffix}.jsonl"


def runs_path(games_path: Path) -> Path:
    """Sidecar log of the invocations that played games into ``games_path``."""
    return games_path.with_suffix(".runs.json")


def record_play_run(path: Path, played: int, wall: float) -> list[dict[str, Any]]:
    """Append this invocation to the play log if it played games; return the log.

    A re-analysis or a resumed run replays nothing it has recorded, so the
    receipt's wall time alone would understate the cost of the games; the
    log keeps every invocation that played some.
    """
    runs: list[dict[str, Any]] = json.loads(path.read_text()) if path.is_file() else []
    if played:
        runs.append(
            {
                "date": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
                "games_played": played,
                "wall_seconds": round(wall, 1),
                "workers": WORKERS,
            }
        )
        path.write_text(json.dumps(runs, indent=1) + "\n", encoding="utf-8")
    return runs


# ---------------------------------------------------------- distinguishability


def reference_positions(openings_used: int, every: int = 3, plies: int = 24) -> list[Any]:
    """The fixed positions for the divergence measures (agent to move).

    From each of the first ``openings_used`` suite openings, a 24-ply self-play
    of the declared tactician type (seed 1700 + opening) is sampled every
    ``every`` plies, so both colours are to move.
    """
    from gnn_chess.gnn.binding import bind_full_board
    from gnn_chess.models import load
    from gnn_chess.oracle.game import Game
    from gnn_chess.play.agents import TypedOpponent
    from gnn_chess.rating.openings import openings

    types = bind_full_board(load("full_board_m5")).types
    out = []
    for k, opening in enumerate(openings()[:openings_used]):
        game = Game.from_position(opening.position)
        sampler = TypedOpponent(types, types.names.index("tactician"), seed=1700 + k)
        for ply in range(plies):
            if game.outcome(claim_draws=True) is not None:
                break
            if ply % every == 0:
                out.append(game.position)
            game.push(sampler.select_move(game))
    return out


def _reply_features(positions: Sequence[Any]) -> list[list[tuple[np.ndarray, int]]]:
    """For each position, each agent move's (reply features, replying colour)."""
    from gnn_chess.encode.features import features
    from gnn_chess.oracle.board import legal_moves, push

    grouped = []
    for position in positions:
        children = []
        for move in legal_moves(position):
            child = push(position, move)
            replies = legal_moves(child)
            if replies:
                feats = np.stack([features(push(child, r)) for r in replies])
                children.append((feats, child.turn))
        if children:
            grouped.append(children)
    return grouped


def _js(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    terms = 0.0
    for a in (p, q):
        mask = a > 0
        terms += 0.5 * float(np.sum(a[mask] * (np.log(a[mask]) - np.log(m[mask]))))
    return max(terms, 0.0)


def distinguishability(
    shrinkages: Sequence[float], positions: Sequence[Any]
) -> list[dict[str, Any]]:
    """Divergence between the types' reply distributions at each shrinkage.

    Over every legal agent move from every reference position (the replying
    side to move): the mean pairwise Jensen-Shannon divergence among the
    positive-precision ("typed") hypotheses and among all four; the mutual
    information between type and reply under the declared prior and under a
    uniform prior over the typed hypotheses; and the probing headroom, the
    mean over reference positions of the most informative agent move's
    information minus the average move's (typed prior). All in nats.
    """
    from gnn_chess.aif.efe import mutual_information
    from gnn_chess.gnn.binding import bind_full_board
    from gnn_chess.models import load

    declared = bind_full_board(load("full_board_m5"))
    grouped = _reply_features(positions)
    typed = [k for k in range(declared.types.size) if declared.types.beta[k] > 0]
    typed_prior = np.zeros(declared.types.size)
    typed_prior[typed] = 1.0 / len(typed)
    out = []
    for s in shrinkages:
        types = declared.types.shrunk(s)
        js_typed: list[float] = []
        js_all: list[float] = []
        info_prior: list[float] = []
        info_typed: list[float] = []
        headroom: list[float] = []
        for children in grouped:
            per_move = []
            for feats, mover in children:
                lik = types.likelihood(feats, mover)
                pairs_typed = [_js(lik[i], lik[j]) for i in typed for j in typed if i < j]
                pairs_all = [
                    _js(lik[i], lik[j]) for i in range(types.size) for j in range(i + 1, types.size)
                ]
                js_typed.append(float(np.mean(pairs_typed)))
                js_all.append(float(np.mean(pairs_all)))
                info_prior.append(mutual_information(declared.D_type, lik))
                gain = mutual_information(typed_prior, lik)
                info_typed.append(gain)
                per_move.append(gain)
            headroom.append(max(per_move) - float(np.mean(per_move)))
        out.append(
            {
                "key": _key(s),
                "shrinkage": s,
                "js_typed": _r(np.mean(js_typed), 5),
                "js_all": _r(np.mean(js_all), 5),
                "information_prior": _r(np.mean(info_prior), 5),
                "information_typed": _r(np.mean(info_typed), 5),
                "headroom_typed": _r(np.mean(headroom), 5),
                "relative_headroom": _r(np.mean(headroom) / max(np.mean(info_typed), 1e-300), 3),
                "positions": len(grouped),
                "agent_moves": len(js_typed),
            }
        )
    return out


# ------------------------------------------------------------------ games


def game_index(s: float, truth: str, opening: int, colour: int, replicate: int, w: float) -> int:
    """A schedule index that does not depend on which subset of cells is played.

    Positions in the full grid (shrinkage, all four type names, 16 opening
    slots, colour, 16 replicate slots, weight), so a run with more replicates
    or cells resumes every game an earlier run recorded.
    """
    from gnn_chess.rating.players import PROBING_WEIGHTS, TYPE_INDEX, TYPE_SHRINKAGES

    type_names = ("uniform", *TYPE_INDEX)
    digits = (
        (replicate, 16),
        (TYPE_SHRINKAGES.index(s), len(TYPE_SHRINKAGES)),
        (type_names.index(truth), len(type_names)),
        (opening, 16),
        (colour, 2),
        (PROBING_WEIGHTS.index(w), len(PROBING_WEIGHTS)),
    )
    index = 0
    for value, base in digits:
        if not 0 <= value < base:
            raise ValueError("cell outside the E17 grid")
        index = index * base + value
    return index


def schedule(
    shrinkages: Sequence[float],
    weights: Sequence[float],
    types: Sequence[str],
    opening_indices: Sequence[int],
    replicates: int,
    ply_cap: int,
) -> list[GameSpec]:
    """Every (s, true type, opening, colour, replicate) unit, played once per omega.

    The seed depends on the unit only, so the omega arms of a unit meet the
    same opponent sampler and their games coincide until the agent's choices
    differ (common random numbers). Replicates are outermost, so an
    interrupted run has finished whole replicates first, and the omega arms of
    a unit are adjacent.
    """
    from gnn_chess.rating.players import probing_agent, probing_opponent
    from gnn_chess.rating.tournament import GameSpec

    specs: list[GameSpec] = []
    for r in range(replicates):
        for s in shrinkages:
            for name in types:
                for k in opening_indices:
                    for colour in (0, 1):
                        seed = _cell_seed(f"{s:g}", name, k, colour, r)
                        for w in weights:
                            agent, opponent = probing_agent(s, w), probing_opponent(name, s)
                            white, black = (agent, opponent) if colour == 0 else (opponent, agent)
                            index = game_index(s, name, k, colour, r, w)
                            specs.append(GameSpec(index, white, black, k, seed, ply_cap))
    return specs


def probe(agent: GNNChessAgent, truth: str) -> dict[str, Any]:
    """The agent's type posterior and the decisions its information weight changed.

    A decision is "changed" when the chosen move differs from the omega = 0
    choice on the same evaluations: the lowest pragmatic value (expected cost
    plus continuation), ties broken by UCI as the planner does. At horizon 2
    the pragmatic terms of G are independent of omega, so this is what the
    omega = 0 agent would have played in that position.
    """
    k = agent.type_names.index(truth)
    log_truth = []
    mode_correct = []
    for obs in agent.observations:
        log_truth.append(_r(math.log(max(float(obs.posterior[k]), 1e-300)), 5))
        mode_correct.append(int(np.argmax(obs.posterior)) == k)
    changed_plies = []
    cost = info = chosen_info = 0.0
    for d in agent.decisions:
        evs = d.evaluations
        pragmatic = [(e.efe.expected_cost + e.efe.future, e.move.uci()) for e in evs]
        base = min(range(len(evs)), key=lambda i: pragmatic[i])
        chosen = next(i for i, e in enumerate(evs) if e.move == d.move)
        chosen_info += evs[chosen].efe.epistemic
        if chosen != base:
            changed_plies.append(d.ply)
            cost += pragmatic[chosen][0] - pragmatic[base][0]
            info += evs[chosen].efe.epistemic - evs[base].efe.epistemic
    return {
        "truth": truth,
        "log_prior": _r(math.log(float(agent.params.D_type[k])), 5),
        "log_truth": log_truth,
        "mode_correct": mode_correct,
        "posteriors": [[_r(p, 5) for p in obs.posterior] for obs in agent.observations],
        "decisions": len(agent.decisions),
        "changed": len(changed_plies),
        "changed_plies": changed_plies,
        "cost_paid_nats": _r(cost, 5),
        "information_bought_nats": _r(info, 5),
        "information_chosen_nats": _r(chosen_info, 5),
    }


def play_probe(spec: GameSpec) -> dict[str, Any]:
    """Play one E17 game; the record adds ``probe`` (the agent's diagnostics)."""
    from gnn_chess.aif.agent import GNNChessAgent
    from gnn_chess.rating.players import BY_NAME
    from gnn_chess.rating.tournament import play_with_agents

    record, (white, black) = play_with_agents(spec)
    side = "white" if BY_NAME[spec.white].group == "gnn-probing" else "black"
    agent, opponent = (white, spec.black) if side == "white" else (black, spec.white)
    assert isinstance(agent, GNNChessAgent)
    settings = BY_NAME[record[side]].settings
    record["probe"] = {
        "agent": side,
        "shrinkage": float(settings["type_shrinkage"]),
        "weight": float(settings["epistemic_weight"]),
        **probe(agent, str(BY_NAME[opponent].settings["type"])),
    }
    return record


def _carry(values: Sequence[Any], m: int, initial: Any) -> Any:
    """The value after ``m`` opponent moves; a finished game keeps its last value."""
    if m <= 0 or not values:
        return initial
    return values[min(m, len(values)) - 1]


def identification(mode_correct: Sequence[bool], window: int = WINDOW) -> int:
    """First opponent move from which the mode stays on the truth, within ``window``.

    The last observed mode is carried to the end of the window (the belief no
    longer changes once the game is over); ``window + 1`` means not identified.
    """
    modes = [bool(_carry(mode_correct, m, False)) for m in range(1, window + 1)]
    if not modes[-1]:
        return window + 1
    first = window
    while first > 0 and modes[first - 1]:
        first -= 1
    return first + 1


def game_metrics(record: dict[str, Any]) -> dict[str, Any]:
    """One row per game: unit, arm and every per-game measure."""
    p = record["probe"]
    side = p["agent"]
    mover = 0 if side == "white" else 1
    log_truth = p["log_truth"]
    score = float(record["white_score"]) if side == "white" else 1.0 - float(record["white_score"])
    curve = [math.exp(_carry(log_truth, m, p["log_prior"])) for m in range(WINDOW + 1)]
    row: dict[str, Any] = {
        "unit": (p["truth"], int(record["opening"]), side, int(record["seed"])),
        "shrinkage": float(p["shrinkage"]),
        "weight": float(p["weight"]),
        "truth": p["truth"],
        "moves": tuple(record["moves"]),
        "curve": curve,
        "identification": float(identification(p["mode_correct"])),
        "identified": float(bool(_carry(p["mode_correct"], WINDOW, False))),
        "mode_correct_10": float(bool(_carry(p["mode_correct"], 10, False))),
        "log_posterior_10": float(_carry(log_truth, 10, p["log_prior"])),
        "score": score,
        "plies": float(record["plies"]),
        "adjudicated": float(bool(record["adjudicated"])),
        "decisions": float(p["decisions"]),
        "changed": float(p["changed"]),
        "cost": float(p["cost_paid_nats"]),
        "information": float(p["information_bought_nats"]),
        "opponent_moves": float(len(log_truth)),
        "changed_plies": list(p["changed_plies"]),
        # The agent moves on even plies as White (every opening ends with White to move).
        "late_decisions": float(
            sum(1 for ply in range(LATE_PLY, int(record["plies"])) if ply % 2 == mover)
        ),
    }
    for m in CHECKPOINTS:
        row[f"posterior_{m}"] = curve[m]
    return row


# ---------------------------------------------------------------- analysis


def _interval(samples: np.ndarray, digits: int) -> list[float]:
    low, high = np.percentile(samples, [2.5, 97.5])
    return [_r(low, digits), _r(high, digits)]


def _benefit_reading(
    measure: dict[str, Any], s: float, w: float, point: float, low: float, high: float, p: float
) -> str:
    d = measure["digits"]
    head = (
        f"At s = {s:g}, omega = {w:g} against omega = 0 changes the {measure['label']} by "
        f"{point:+.{d}f} {measure['unit']} [{low:+.{d}f}, {high:+.{d}f}], P(benefit > 0) = {p:.2f}"
    )
    if low > 0:
        return head + ": a clear benefit."
    if high < 0:
        return head + ": clearly worse than omega = 0."
    if low == high == 0:
        return head + ": no effect (the 95% interval is the single value zero)."
    return head + ": no clear effect (the interval includes zero)."


def _slope_reading(measure: dict[str, Any], w: float, slope: float, low: float, high: float) -> str:
    d = measure["digits"] + 1
    head = (
        f"The benefit of omega = {w:g} to the {measure['label']} changes by {slope:+.{d}f} "
        f"{measure['unit']} per unit of shrinkage s [{low:+.{d}f}, {high:+.{d}f}]"
    )
    if low > 0:
        return head + ": it clearly grows as the types become harder to distinguish."
    if high < 0:
        return head + ": it clearly shrinks as the types become harder to distinguish."
    if low == high == 0:
        return head + ": no trend (the 95% interval is the single value zero)."
    return head + ": no clear trend (the interval includes zero)."


def _slope(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares slope of each row of ``y`` (shape [B, n]) against ``x``."""
    xc = x - x.mean()
    result: np.ndarray = (y - y.mean(axis=-1, keepdims=True)) @ xc / float(xc @ xc)
    return result


def column(games: dict[Any, dict[str, Any]], units: list[Any], metric: str) -> np.ndarray:
    """One measure (or the posterior curve) of each unit's game, in unit order."""
    return np.array([games[u][metric] for u in units], dtype=np.float64)


def analyse(rows: list[dict[str, Any]], samples: int, seed: int = 17) -> Result:
    """Per-(s, omega) summaries, probing benefits and their trend with s.

    The resampling unit is a paired unit (s, true type, opening, colour, seed)
    with one game per omega; units are resampled with replacement within each
    (s, true type) stratum, the same draw for every omega and measure, so
    every contrast is paired.
    """
    shrinkages = sorted({r["shrinkage"] for r in rows})
    weights = sorted({r["weight"] for r in rows})
    if 0.0 not in weights:
        raise ValueError("E17 needs the omega = 0 arm as the reference")
    rng = np.random.default_rng(seed)
    by_cell: dict[tuple[float, float], dict[Any, dict[str, Any]]] = {}
    for r in rows:
        by_cell.setdefault((r["shrinkage"], r["weight"]), {})[r["unit"]] = r
    cells: list[dict[str, Any]] = []
    benefits: dict[str, list[dict[str, Any]]] = {m: [] for m in MEASURES}
    boot_benefit: dict[tuple[str, float], list[np.ndarray]] = {}
    point_benefit: dict[tuple[str, float], list[float]] = {}
    incomplete = 0
    for s in shrinkages:
        unit_sets = [set(by_cell.get((s, w), {})) for w in weights]
        complete = set.intersection(*unit_sets)
        incomplete += len(set.union(*unit_sets) - complete)
        units = sorted(complete)
        strata: dict[str, list[int]] = {}
        for i, u in enumerate(units):
            strata.setdefault(u[0], []).append(i)
        idx = np.concatenate(
            [
                np.asarray(members)[rng.integers(0, len(members), size=(samples, len(members)))]
                for members in strata.values()
            ],
            axis=1,
        )
        reference = by_cell[(s, 0.0)]
        for w in weights:
            games = by_cell[(s, w)]
            identical = np.array(
                [games[u]["moves"] == reference[u]["moves"] for u in units], dtype=np.float64
            )
            cell: dict[str, Any] = {
                "cell": _key(s, w),
                "shrinkage": s,
                "weight": w,
                "games": len(units),
                "identical_to_omega0": _r(identical.mean(), 3),
            }
            for name, metric, digits in (
                ("identification", "identification", 2),
                ("identified", "identified", 3),
                ("posterior_5", "posterior_5", 3),
                ("posterior_10", "posterior_10", 3),
                ("log_posterior_10", "log_posterior_10", 3),
                ("mode_correct_10", "mode_correct_10", 3),
                ("score", "score", 3),
                ("plies", "plies", 1),
                ("adjudicated", "adjudicated", 3),
                ("opponent_moves", "opponent_moves", 1),
            ):
                x = column(games, units, metric)
                cell[name] = _r(x.mean(), digits)
                low, high = _interval(x[idx].mean(axis=1), digits)
                cell[f"{name}_low"], cell[f"{name}_high"] = low, high
            decisions, changed = column(games, units, "decisions"), column(games, units, "changed")
            cost, info = column(games, units, "cost"), column(games, units, "information")
            boot_dec = decisions[idx].sum(axis=1)
            cell["decisions"] = int(decisions.sum())
            cell["changed_fraction"] = _r(changed.sum() / max(decisions.sum(), 1.0), 4)
            cell["changed_fraction_low"], cell["changed_fraction_high"] = _interval(
                changed[idx].sum(axis=1) / np.maximum(boot_dec, 1.0), 4
            )
            cell["cost_per_decision_nats"] = _r(cost.sum() / max(decisions.sum(), 1.0), 5)
            cell["cost_per_decision_low"], cell["cost_per_decision_high"] = _interval(
                cost[idx].sum(axis=1) / np.maximum(boot_dec, 1.0), 5
            )
            cell["information_per_decision_nats"] = _r(info.sum() / max(decisions.sum(), 1.0), 5)
            cell["information_per_decision_low"], cell["information_per_decision_high"] = _interval(
                info[idx].sum(axis=1) / np.maximum(boot_dec, 1.0), 5
            )
            n_changed = changed.sum()
            cell["cost_per_change_nats"] = _r(cost.sum() / n_changed, 4) if n_changed else None
            cell["information_per_change_nats"] = (
                _r(info.sum() / n_changed, 4) if n_changed else None
            )
            plies_changed = np.array(
                [ply for u in units for ply in games[u]["changed_plies"]], dtype=np.float64
            )
            late = column(games, units, "late_decisions")
            cell["changed_median_ply"] = (
                _r(np.median(plies_changed), 1) if plies_changed.size else None
            )
            cell["changed_late_fraction"] = (
                _r(np.mean(plies_changed >= LATE_PLY), 3) if plies_changed.size else None
            )
            cell["decisions_late_fraction"] = _r(late.sum() / max(decisions.sum(), 1.0), 3)
            c = column(games, units, "curve")
            cell["posterior_curve"] = [_r(v, 4) for v in c.mean(axis=0)]
            boot_curve = c[idx].mean(axis=1)
            cell["posterior_curve_low"] = [_r(v, 4) for v in np.percentile(boot_curve, 2.5, axis=0)]
            cell["posterior_curve_high"] = [
                _r(v, 4) for v in np.percentile(boot_curve, 97.5, axis=0)
            ]
            cells.append(cell)
            if w == 0.0:
                continue
            for key, measure in MEASURES.items():
                metric = measure["metric"]
                d = measure["sign"] * (
                    column(games, units, metric) - column(reference, units, metric)
                )
                boot = d[idx].mean(axis=1)
                point = float(d.mean())
                low, high = _interval(boot, measure["digits"])
                p_pos = float(np.mean(boot > 0))
                benefits[key].append(
                    {
                        "contrast": _key(s, w),
                        "shrinkage": s,
                        "weight": w,
                        "benefit": _r(point, measure["digits"]),
                        "low": low,
                        "high": high,
                        "p_positive": _r(p_pos, 3),
                        "p_negative": _r(float(np.mean(boot < 0)), 3),
                        "games": len(units),
                        "identical_to_omega0": cell["identical_to_omega0"],
                        "reading": _benefit_reading(
                            measure, s, w, _r(point, measure["digits"]), low, high, p_pos
                        ),
                    }
                )
                boot_benefit.setdefault((key, w), []).append(boot)
                point_benefit.setdefault((key, w), []).append(point)
    trend: dict[str, list[dict[str, Any]]] = {m: [] for m in MEASURES}
    x = np.array(shrinkages, dtype=np.float64)
    if len(shrinkages) >= 2:
        for (key, w), boots in boot_benefit.items():
            measure = MEASURES[key]
            d = measure["digits"] + 1
            slope = float(_slope(x, np.array(point_benefit[(key, w)]))[()])
            boot_slope = _slope(x, np.stack(boots, axis=1))
            low, high = _interval(boot_slope, d)
            trend[key].append(
                {
                    "contrast": f"w{w:g}",
                    "weight": w,
                    "slope": _r(slope, d),
                    "low": low,
                    "high": high,
                    "p_positive": _r(float(np.mean(boot_slope > 0)), 3),
                    "reading": _slope_reading(measure, w, _r(slope, d), low, high),
                }
            )
    return {
        "cells": cells,
        "benefits": benefits,
        "trend": trend,
        "translation": _translation(rows),
        "incomplete_units": incomplete,
    }


def _translation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Does faster identification go with a better score? Paired, at the largest omega."""
    top = max(r["weight"] for r in rows)
    base = {(r["shrinkage"], r["unit"]): r for r in rows if r["weight"] == 0.0}
    pairs = [
        (base[(r["shrinkage"], r["unit"])], r)
        for r in rows
        if r["weight"] == top and (r["shrinkage"], r["unit"]) in base
    ]
    d_id = np.array([b["identification"] - r["identification"] for b, r in pairs])
    d_score = np.array([r["score"] - b["score"] for b, r in pairs])
    scores = np.array([r["score"] for r in rows])
    out: dict[str, Any] = {
        "weight": top,
        "pairs": len(pairs),
        "won_fraction": _r(float(np.mean(scores == 1.0)), 3),
        "score_differs_fraction": _r(float(np.mean(d_score != 0)), 3) if pairs else None,
        "identification_differs_fraction": _r(float(np.mean(d_id != 0)), 3) if pairs else None,
        "correlation": None,
    }
    if pairs and np.std(d_id) > 0 and np.std(d_score) > 0:
        out["correlation"] = _r(float(np.corrcoef(d_id, d_score)[0, 1]), 3)
    if not pairs:
        out["reading"] = f"No paired games at omega = {top:g} against 0."
        return out
    reading = (
        f"The agent won {out['won_fraction']:.1%} of all games. Across {len(pairs)} paired "
        f"games at omega = {top:g} against 0, the identification move differs in "
        f"{out['identification_differs_fraction']:.1%} and the score in "
        f"{out['score_differs_fraction']:.1%}"
    )
    if out["correlation"] is None:
        reading += "; with no joint variation there is no evidence either way."
    else:
        reading += (
            f"; the correlation between identifying sooner and scoring more is "
            f"{out['correlation']:+.3f}."
        )
    if out["won_fraction"] >= 0.95:
        reading += (
            " With the score at its ceiling, these games cannot show whether faster "
            "identification buys score."
        )
    out["reading"] = reading
    return out


def _hypothesis(trend: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Verdict on "probing helps identification more as types become harder to distinguish"."""
    out: dict[str, Any] = {}
    for key in ("identification", "posterior_10"):
        rows = [
            t for t in trend.get(key, []) if t["weight"] == max(t["weight"] for t in trend[key])
        ]
        if not rows:
            continue
        t = rows[0]
        verdict = (
            "supported" if t["low"] > 0 else "contradicted" if t["high"] < 0 else "not resolved"
        )
        out[key] = {"weight": t["weight"], "verdict": verdict, "slope": t["slope"]}
    return out


def _play_games(
    specs: Sequence[GameSpec], games_path: Path
) -> tuple[list[dict[str, Any]], float, int, list[dict[str, Any]]]:
    """Resume or play the scheduled games and record play from this invocation."""
    from gnn_chess.rating.tournament import game_key, read_jsonl, write_jsonl
    from gnn_chess.rating.tournament import run as run_games

    checkpoint = games_path.with_suffix(".partial.jsonl")
    if games_path.exists() and not checkpoint.exists():
        # Re-analysis: games already played are loaded, not replayed.
        checkpoint.write_bytes(games_path.read_bytes())
    before = read_jsonl(checkpoint) if checkpoint.exists() else []
    known = {game_key(record) for record in before}
    start = time.perf_counter()
    records = run_games(specs, workers=WORKERS, checkpoint=checkpoint, play_game=play_probe)
    wall = time.perf_counter() - start
    write_jsonl(records, games_path)
    checkpoint.unlink()
    played = sum(1 for record in records if game_key(record) not in known)
    runs = record_play_run(runs_path(games_path), played, wall)
    return records, wall, played, runs


def run(quick: bool) -> Result:
    from gnn_chess.rating.openings import openings
    from gnn_chess.rating.players import PROBING_WEIGHTS, TYPE_SHRINKAGES
    from gnn_chess.rating.tournament import ADJUDICATION_MARGIN, PLY_CAP

    if quick:
        weights: tuple[float, ...] = (0.0, 16.0)
        types: tuple[str, ...] = ("materialist", "tactician")
        opening_indices = [0]
        replicates, ply_cap, samples, reference_openings = 1, 16, 50, 2
    else:
        weights, types = PROBING_WEIGHTS, TRUE_TYPES
        opening_indices = list(range(len(openings())))
        replicates, ply_cap, samples, reference_openings = REPLICATES, PLY_CAP, 1000, 8
    shrinkages = TYPE_SHRINKAGES
    start = time.perf_counter()
    divergence = distinguishability(shrinkages, reference_positions(reference_openings))
    divergence_seconds = time.perf_counter() - start

    specs = schedule(shrinkages, weights, types, opening_indices, replicates, ply_cap)
    games_path = paths(quick)
    records, wall, played, runs = _play_games(specs, games_path)

    rows = [game_metrics(r) for r in records]
    analysis = analyse(rows, samples)
    terminations: dict[str, int] = {}
    for r in records:
        terminations[str(r["termination"])] = terminations.get(str(r["termination"]), 0) + 1
    agent_seconds = sum(float(r["compute"][r["probe"]["agent"]]["seconds"]) for r in records)
    agent_moves = sum(int(r["compute"][r["probe"]["agent"]]["moves"]) for r in records)
    return {
        "protocol": {
            "shrinkages": list(shrinkages),
            "weights": list(weights),
            "true_types": list(types),
            "openings": len(opening_indices),
            "colours": 2,
            "replicates": replicates,
            "games_per_cell": len(opening_indices) * 2 * replicates * len(types),
            "games": len(records),
            "ply_cap": ply_cap,
            "adjudication_margin_pawns": ADJUDICATION_MARGIN,
            "default_ply_cap": PLY_CAP,
            "horizon_plies": 2,
            "identification_window": WINDOW,
            "checkpoints": list(CHECKPOINTS),
            "workers": WORKERS,
            "bootstrap_samples": samples,
            "reference_positions": divergence[0]["positions"] if divergence else 0,
        },
        "wall_seconds": round(wall, 1),
        "distinguishability_seconds": round(divergence_seconds, 1),
        "resumed_games": len(records) - played,
        "games_played": played,
        "play_runs": runs,
        "play_wall_seconds": round(sum(float(r["wall_seconds"]) for r in runs), 1),
        "agent_seconds_per_move": _r(agent_seconds / max(agent_moves, 1), 4),
        "terminations": terminations,
        "adjudicated_games": sum(1 for r in records if r["adjudicated"]),
        "games_file": str(games_path.relative_to(ROOT)),
        "distinguishability": divergence,
        **analysis,
        "hypothesis": _hypothesis(analysis["trend"]),
    }


# ------------------------------------------------------------------ render


def _fmt_interval(value: Any, low: Any, high: Any) -> str:
    return f"{value} [{low}, {high}]"


def _timing(result: Result) -> str:
    p = result["protocol"]
    runs = result.get("play_runs") or []
    if not runs:
        return f"{p['workers']} workers, {result['wall_seconds']} s wall time"
    text = (
        f"{result['play_wall_seconds']} s of wall time playing the games on {p['workers']} "
        f"workers over {len(runs)} invocation(s)"
    )
    if not result.get("games_played"):
        return text + "; this invocation re-analysed the recorded games without replaying any"
    if result.get("resumed_games"):
        return text + f"; {result['resumed_games']} games resumed from an earlier invocation"
    return text


def render(result: Result) -> list[str]:
    p = result["protocol"]
    cells = result["cells"]
    lines = [
        f"{p['games']} games: shrinkage s in {', '.join(f'{s:g}' for s in p['shrinkages'])} "
        f"× omega in {', '.join(f'{w:g}' for w in p['weights'])} × true type "
        f"({', '.join(p['true_types'])}) × {p['openings']} openings × both colours × "
        f"{p['replicates']} replicate(s) ({p['games_per_cell']} games per (s, omega) cell); "
        f"horizon 2, ply cap {p['ply_cap']}, adjudication at {p['adjudication_margin_pawns']} "
        f"pawns ({result['adjudicated_games']} adjudicated); {_timing(result)}. Intervals: "
        f"{p['bootstrap_samples']} bootstrap replicates of paired units stratified by "
        "(s, true type). The omega arms share opponent seeds.",
        "",
        "Distinguishability of the types' reply distributions over "
        f"{p['reference_positions']} reference positions and every legal agent move from them "
        "(nats): mean pairwise Jensen-Shannon divergence among the three typed hypotheses and "
        "among all four; mutual information between type and reply under the declared prior "
        "and under a uniform prior on the typed hypotheses; probing headroom (most informative "
        "move minus the average move, typed prior) and its ratio to the average.",
        "",
        *table(
            [
                "s",
                "JS typed",
                "JS all",
                "I (declared prior)",
                "I (typed prior)",
                "Headroom",
                "Headroom / I",
            ],
            [
                [
                    f"{d['shrinkage']:g}",
                    d["js_typed"],
                    d["js_all"],
                    d["information_prior"],
                    d["information_typed"],
                    d["headroom_typed"],
                    d.get("relative_headroom", "—"),
                ]
                for d in result["distinguishability"]
            ],
        ),
        "",
        f"Identification per (s, omega): the stable identification move within "
        f"{p['identification_window']} opponent moves ({p['identification_window'] + 1} = not "
        "identified), the fraction identified, the truth's posterior after 5 and 10 opponent "
        "moves (a finished game keeps its last posterior), score and game length.",
        "",
        *table(
            [
                "s",
                "omega",
                "Games",
                "Identification move",
                "Identified",
                "Posterior after 5",
                "Posterior after 10",
                "Score",
                "Plies",
            ],
            [
                [
                    f"{c['shrinkage']:g}",
                    f"{c['weight']:g}",
                    c["games"],
                    _fmt_interval(
                        c["identification"], c["identification_low"], c["identification_high"]
                    ),
                    c["identified"],
                    _fmt_interval(c["posterior_5"], c["posterior_5_low"], c["posterior_5_high"]),
                    _fmt_interval(c["posterior_10"], c["posterior_10_low"], c["posterior_10_high"]),
                    _fmt_interval(c["score"], c["score_low"], c["score_high"]),
                    c["plies"],
                ]
                for c in cells
            ],
        ),
        "",
        "Decisions per (s, omega > 0), against the omega = 0 choice on the same evaluations: "
        "the fraction changed, the expected cost paid and information bought (nats per "
        "decision and per changed decision), the median ply of a change and the share of "
        f"changes from ply {LATE_PLY} on (beside the share of all decisions from ply {LATE_PLY}), "
        "and the fraction of games identical to the paired omega = 0 game.",
        "",
        *table(
            [
                "s",
                "omega",
                "Changed",
                "Cost / decision",
                "Information / decision",
                "Cost / change",
                "Information / change",
                "Median ply",
                f"Changes from ply {LATE_PLY}",
                f"Decisions from ply {LATE_PLY}",
                "Identical games",
            ],
            [
                [
                    f"{c['shrinkage']:g}",
                    f"{c['weight']:g}",
                    _fmt_interval(
                        c["changed_fraction"], c["changed_fraction_low"], c["changed_fraction_high"]
                    ),
                    c["cost_per_decision_nats"],
                    c.get("information_per_decision_nats", "—"),
                    c["cost_per_change_nats"],
                    c["information_per_change_nats"],
                    c.get("changed_median_ply", "—"),
                    c.get("changed_late_fraction", "—"),
                    c.get("decisions_late_fraction", "—"),
                    c["identical_to_omega0"],
                ]
                for c in cells
                if c["weight"] > 0
            ],
        ),
    ]
    for key in ("identification", "posterior_10", "score", "plies_saved"):
        rows = result["benefits"].get(key, [])
        if not rows:
            continue
        m = MEASURES[key]
        lines += [
            "",
            f"Probing benefit, {m['label']} ({m['unit']}; omega minus omega = 0, paired):",
            "",
            *table(
                ["s", "omega", "Benefit", "95% interval", "P(> 0)", "P(< 0)"],
                [
                    [
                        f"{b['shrinkage']:g}",
                        f"{b['weight']:g}",
                        b["benefit"],
                        f"[{b['low']}, {b['high']}]",
                        b["p_positive"],
                        b["p_negative"],
                    ]
                    for b in rows
                ],
            ),
        ]
    readings = [
        t["reading"]
        for key in ("identification", "posterior_10", "score", "plies_saved")
        for t in result["trend"].get(key, [])
    ]
    if readings:
        lines += ["", "Trend of the benefit with s (least-squares slope over the s grid):", ""]
        lines += [f"- {text}" for text in readings]
    verdicts = result.get("hypothesis", {})
    if verdicts:
        lines += [
            "",
            "Hypothesis (probing helps identification more as the types become harder to "
            "distinguish), judged on the slope of the largest weight's benefit: "
            + "; ".join(
                f"{MEASURES[k]['label']}: {v['verdict']} (slope {v['slope']})"
                for k, v in verdicts.items()
            )
            + ".",
        ]
    lines += ["", result["translation"]["reading"]]
    return lines


EXPERIMENT = Experiment(
    "E17", "Probing against hard-to-distinguish opponent types", run, render, order=17
)
