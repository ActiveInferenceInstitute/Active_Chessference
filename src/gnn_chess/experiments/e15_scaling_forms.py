"""E15: functional form of strength scaling, from E14's joint ratings.

E13 and E14 summarise internal Elo against log compute with a line and a
quadratic. E15 asks which functional form the measurements support and what
each form implies about returns to compute. It reads E14's receipt (ratings
fitted jointly over E12's and E14's games, and each player's measured compute)
and E14's bootstrap replicates; it plays no games.

Four laws of Elo against ``x = log10(cost per move)`` (``gnn_chess.rating.forms``):
linear, quadratic, a saturating power law in ``N`` and a logistic in ``x``,
fitted by variable projection on two configuration sets:

* ``depth_width``: E14's pooled set, h1, h2 and the horizon x beam grid;
* ``all_gnn``: every searching GNN configuration (positions evaluated > 0).

Noise model: each rating is Gaussian about the law with its bootstrap
variance, known and independent (the inverse-variance weights of E13 and E14),
so ``-2 log L = chi2 + const`` and ``AICc = chi2 + 2k + 2k(k+1)/(n-k-1)``.
Ratings in one pool are correlated, so the Akaike weights are repeated with the
full bootstrap covariance (generalised least squares) as a check. Every form is
refitted on every bootstrap replicate for parameter intervals, derived
quantities and the frequency with which each form has the lowest AICc. Leave-
one-out prediction errors are split into interior points and the two ends,
where leaving a point out turns prediction into extrapolation. The same laws
are fitted against wall seconds per move as a robustness check.
Requires E14.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gnn_chess.experiments import Experiment, Result, table
from gnn_chess.rating import forms as laws

ROOT = Path(__file__).resolve().parents[3]

#: Cost axes: receipt key and description.
AXES: dict[str, tuple[str, str]] = {
    "evaluations": ("evaluations_per_move", "positions evaluated per move"),
    "seconds": ("seconds_per_move", "wall seconds per move"),
}
SET_TITLES = {
    "depth_width": "Depth and width (h1, h2 and the horizon × beam grid)",
    "all_gnn": "Every searching GNN configuration",
}
#: Share of the gain from the cheapest configuration to the asymptote.
FRACTION = 0.9
#: A step is expressed per doubling of cost only if cost changes by at least sqrt 2 (E14).
MIN_DOUBLINGS = 0.5
QUICK_REPLICATES = 100
#: Fewest configurations for a set: the logistic's AICc needs n > k + 1 = 5.
MIN_POINTS = 6
NOISE_MODEL = (
    "each configuration's rating is Gaussian about the law with its bootstrap variance "
    "(floored at 1 Elo^2), known and independent; -2 log L = chi2 + const, "
    "AICc = chi2 + 2k + 2k(k+1)/(n-k-1) with k the parameters of the mean"
)
DIGITS = {"alpha": 3, "k": 3, "x0": 3, "intercept": 2, "slope": 2, "a": 2, "b": 2, "c": 2}


def _r(x: float, digits: int = 1) -> float:
    return round(float(x), digits) + 0.0


def _sig(x: float, digits: int = 4) -> float:
    """``x`` to ``digits`` significant figures (costs span several decades)."""
    value = float(x)
    if value == 0.0 or not math.isfinite(value):
        return value
    return _r(value, digits - 1 - math.floor(math.log10(abs(value))))


def _interval(samples: np.ndarray, digits: int = 1) -> list[float]:
    low, high = np.percentile(samples, [2.5, 97.5])
    return [_r(low, digits), _r(high, digits)]


def _sig_interval(samples: np.ndarray) -> list[float]:
    low, high = np.percentile(samples, [2.5, 97.5])
    return [_sig(low), _sig(high)]


def load(receipt: Path, root: Path) -> tuple[Result, dict[str, list[float]], str]:
    """E14's result, its joint bootstrap replicates and the commit E14 was measured at."""
    if not receipt.is_file():
        raise RuntimeError(f"E15 reads E14's receipt {receipt}, which is missing; run E14 first")
    entry = json.loads(receipt.read_text(encoding="utf-8")).get("experiments", {}).get("E14")
    if entry is None:
        raise RuntimeError(
            f"E15 needs E14 in {receipt}; run "
            "`uv run --locked --no-sync python scripts/run_experiments.py --only E14` first"
        )
    result: Result = entry["result"]
    boot_path = root / result["bootstrap_file"]
    if not boot_path.is_file():
        raise RuntimeError(
            f"E15 needs E14's joint bootstrap replicates {boot_path}, which are missing; "
            "rerun E14 (its games are reloaded, not replayed)"
        )
    boot: dict[str, list[float]] = json.loads(boot_path.read_text(encoding="utf-8"))
    commit = str(entry.get("environment", {}).get("commit", "unknown"))
    return result, boot, commit


def run_from(receipt: Path, root: Path, quick: bool) -> Result:
    e14, boot, commit = load(receipt, root)
    result = analyse(e14, boot, QUICK_REPLICATES if quick else None)
    result["source"]["e14_commit"] = commit
    return result


def run(quick: bool) -> Result:
    return run_from(ROOT / "output" / "results.json", ROOT, quick)


def configuration_sets(e14: Result) -> dict[str, list[str]]:
    """The two configuration sets, in receipt order."""
    ratings = [r["player"] for r in e14["joint_ratings"]]
    compute = e14["compute"]
    searching = [
        n
        for n in ratings
        if n.startswith("gnn-")
        and n in compute
        and float(compute[n]["evaluations_per_move"]) > 0
        and float(compute[n]["seconds_per_move"]) > 0
    ]
    pooled = [n for n in e14["pooled"]["players"] if n in searching]
    return {"depth_width": pooled, "all_gnn": searching}


def analyse(
    e14: Result, boot: Mapping[str, Sequence[float]], replicates: int | None = None
) -> Result:
    """Fit, compare and bootstrap every law on both sets and both cost axes."""
    sets = configuration_sets(e14)
    missing = sorted({n for names in sets.values() for n in names if n not in boot})
    if missing:
        raise RuntimeError(f"E14's bootstrap replicates lack {missing}")
    depth = e14.get("sweeps", {}).get("depth", {})
    depth_points = [p["player"] for p in depth.get("points", []) if p["player"] in e14["compute"]]
    samples = len(next(iter(boot.values())))
    used = min(samples, replicates) if replicates else samples
    result: Result = {
        "source": {
            "experiment": "E14",
            "joint_games": e14.get("protocol", {}).get("joint_games"),
            "bootstrap_file": e14.get("bootstrap_file"),
            "replicates": used,
        },
        "noise_model": NOISE_MODEL,
        "forms": {
            k: {"label": f.label, "formula": f.formula, "parameters": list(f.parameters)}
            for k, f in laws.FORMS.items()
        },
        "fraction": FRACTION,
        "search_bounds": {
            "alpha": list(laws.ALPHA_BOUNDS),
            "k": list(laws.K_BOUNDS),
            "x0_margin_decades": laws.X0_MARGIN,
        },
    }
    for axis, (key, label) in AXES.items():
        block: Result = {"cost": key, "label": label}
        for name, players in sets.items():
            if len(players) >= MIN_POINTS:
                block[name] = _analyse_set(
                    players,
                    key,
                    e14,
                    boot,
                    used,
                    depth_points,
                    depth.get("steps", []),
                )
        result[axis] = block
    return result


@dataclass(frozen=True)
class SetFits:
    """Every law fitted to one configuration set on one cost axis, point and replicates."""

    names: list[str]
    cost: dict[str, float]
    x: np.ndarray
    y: np.ndarray
    replicates: np.ndarray  # (R, n) bootstrap ratings
    variance: np.ndarray  # (n,) bootstrap variances, floored at 1
    x_ref: float
    point: dict[str, laws.Fits]
    reps: dict[str, laws.Fits]


def fit_set(
    names: list[str], key: str, e14: Result, boot: Mapping[str, Sequence[float]], replicates: int
) -> SetFits:
    """Fit every law to ``names`` against ``log10(compute[key])`` with inverse bootstrap-
    variance weights, on the point ratings and on the first ``replicates`` replicates.

    Shared by the analysis and the figures, so a drawn band is the band analysed.
    """
    ratings = {r["player"]: r for r in e14["joint_ratings"]}
    cost = {n: float(c[key]) for n, c in e14["compute"].items() if float(c[key]) > 0}
    x = np.array([math.log10(cost[n]) for n in names])
    y = np.array([float(ratings[n]["elo"]) for n in names])
    matrix = np.array([boot[n][:replicates] for n in names], dtype=np.float64).T
    var = np.maximum(np.var(matrix, axis=0), 1.0)
    whiten = laws.diagonal_whitener(1.0 / var)
    x_ref = float(x.min())
    return SetFits(
        names=names,
        cost=cost,
        x=x,
        y=y,
        replicates=matrix,
        variance=var,
        x_ref=x_ref,
        point={f: laws.fit(f, x, y, whiten, x_ref) for f in laws.FORMS},
        reps={f: laws.fit(f, x, matrix, whiten, x_ref) for f in laws.FORMS},
    )


def bands(fits: SetFits, grid: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Each law on ``grid`` (log10 cost) with its pointwise 95% bootstrap band, as Elo and as
    Elo per doubling of cost."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for f, point in fits.point.items():
        reps = fits.reps[f].params
        elo = laws.predict(f, reps, grid, fits.x_ref)
        rate = laws.slope(f, reps, grid, fits.x_ref) * math.log10(2)
        elo_band = np.percentile(elo, [2.5, 97.5], axis=0)
        rate_band = np.percentile(rate, [2.5, 97.5], axis=0)
        out[f] = {
            "elo": laws.predict(f, point.params, grid, fits.x_ref)[0],
            "elo_low": elo_band[0],
            "elo_high": elo_band[1],
            "per_doubling": laws.slope(f, point.params, grid, fits.x_ref)[0] * math.log10(2),
            "per_doubling_low": rate_band[0],
            "per_doubling_high": rate_band[1],
        }
    return out


def _analyse_set(
    names: list[str],
    key: str,
    e14: Result,
    boot: Mapping[str, Sequence[float]],
    replicates: int,
    depth_points: list[str],
    depth_steps: list[dict[str, Any]],
) -> Result:
    fits = fit_set(names, key, e14, boot, replicates)
    x, y, matrix, var, x_ref = fits.x, fits.y, fits.replicates, fits.variance, fits.x_ref
    point, reps = fits.point, fits.reps

    def cost(name: str) -> float:
        return fits.cost[name]

    weights = 1.0 / var
    full = np.cov(matrix, rowvar=False)
    full[np.diag_indices_from(full)] = np.maximum(np.diag(full), 1.0)
    whiten_full = laws.covariance_whitener(full)
    n = len(names)
    cheapest, costliest = names[int(np.argmin(x))], names[int(np.argmax(x))]
    correlation = np.asarray(np.corrcoef(matrix, rowvar=False), dtype=np.float64)
    off_diagonal = correlation[~np.eye(n, dtype=bool)]

    keys = list(laws.FORMS)
    full_fit = {f: laws.fit(f, x, y, whiten_full, x_ref) for f in keys}
    scores = np.array([laws.aicc(point[f].chi2[0], laws.FORMS[f].k, n) for f in keys])
    weight = laws.akaike_weights(scores)
    weight_full = laws.akaike_weights(
        np.array([laws.aicc(full_fit[f].chi2[0], laws.FORMS[f].k, n) for f in keys])
    )
    rep_scores = np.stack([laws.aicc(reps[f].chi2, laws.FORMS[f].k, n) for f in keys], axis=1)
    selected = np.bincount(np.argmin(rep_scores, axis=1), minlength=len(keys)) / len(rep_scores)

    forms_out: dict[str, Any] = {}
    for i, f in enumerate(keys):
        form = laws.FORMS[f]
        params, boot_params = point[f].params[0], reps[f].params
        entry: dict[str, Any] = {
            "k": form.k,
            "chi2": _r(point[f].chi2[0], 2),
            "chi2_per_dof": _r(point[f].chi2[0] / (n - form.k), 2),
            "aicc": _r(scores[i], 2),
            "delta_aicc": _r(scores[i] - scores.min(), 2),
            "akaike_weight": _r(weight[i], 3),
            "akaike_weight_full_covariance": _r(weight_full[i], 3),
            "selected_fraction": _r(selected[i], 3),
            "parameters": {
                p: _r(params[j], DIGITS.get(p, 1)) for j, p in enumerate(form.parameters)
            },
            "intervals": {
                p: _interval(boot_params[:, j], DIGITS.get(p, 1))
                for j, p in enumerate(form.parameters)
            },
            "point_at_bound": bool(point[f].at_bound[0]),
            "at_bound_fraction": _r(float(np.mean(reps[f].at_bound)), 3),
            "loo": _loo(f, names, x, y, weights, np.diag(var), x_ref),
            "per_doubling": {},
        }
        for player in depth_points:
            xp = np.array([math.log10(cost(player))])
            value = laws.slope(f, params, xp, x_ref)[0, 0] * math.log10(2)
            band = laws.slope(f, boot_params, xp, x_ref)[:, 0] * math.log10(2)
            entry["per_doubling"][player] = {
                "cost": _sig(cost(player)),
                "value": _r(value),
                "interval": _interval(band),
            }
        if f == "quadratic":
            entry["peak"] = _peak(params, boot_params, x)
        if f in laws.SATURATING:
            entry["saturation"] = _saturation(f, params, boot_params, x, x_ref, cost(costliest))
        forms_out[f] = entry

    best = keys[int(np.argmax(weight))]
    saturating = max(laws.SATURATING, key=lambda f: float(weight[keys.index(f)]))
    out: Result = {
        "players": names,
        "n": n,
        "cheapest": cheapest,
        "costliest": costliest,
        "cost_range": [_sig(cost(cheapest)), _sig(cost(costliest))],
        "log10_cost_range": [_r(x.min(), 3), _r(x.max(), 3)],
        "mean_rating_correlation": _r(float(np.mean(off_diagonal)), 3),
        "bootstrap_sd": {nm: _r(math.sqrt(var[j])) for j, nm in enumerate(names)},
        "forms": forms_out,
        "best": best,
        "best_weight": _r(weight[keys.index(best)], 3),
        "most_selected": keys[int(np.argmax(selected))],
        "most_selected_fraction": _r(float(np.max(selected)), 3),
        "best_saturating": saturating,
        "steps": _steps(depth_steps, cost, point, reps, x_ref),
    }
    return out


def _loo(
    form: str,
    names: list[str],
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    cov: np.ndarray,
    x_ref: float,
) -> dict[str, Any]:
    """Leave-one-out errors: interior points pooled; each end reported on its own."""
    errors, at_bound = laws.leave_one_out(form, x, y, cov, x_ref)
    interior = np.array(
        [np.min(np.delete(x, i)) <= x[i] <= np.max(np.delete(x, i)) for i in range(x.size)]
    )
    rmse = (
        math.sqrt(
            float(np.sum(weights[interior] * errors[interior] ** 2))
            / float(np.sum(weights[interior]))
        )
        if interior.any()
        else float("nan")
    )
    inner = np.flatnonzero(interior)
    worst = int(inner[np.argmax(np.abs(errors[inner]))]) if inner.size else None
    return {
        "rmse_interior": _r(rmse),
        "interior_points": int(interior.sum()),
        "worst_interior": None
        if worst is None
        else {"player": names[worst], "error": _r(errors[worst])},
        "ends": [
            {
                "player": names[i],
                # A refit that ends on a search bound predicts whatever the bound implies.
                "error": None if at_bound[i] else _r(errors[i]),
                "at_bound": bool(at_bound[i]),
            }
            for i in sorted(np.flatnonzero(~interior), key=lambda i: x[i])
        ],
    }


def _peak(params: np.ndarray, boot_params: np.ndarray, x: np.ndarray) -> dict[str, Any]:
    """Where a concave quadratic in log N turns over (beyond it, it predicts decline)."""
    b, c = boot_params[:, 1], boot_params[:, 2]
    concave = c < 0
    # Clipped so a nearly flat quadratic (c just below 0) cannot overflow 10**x.
    x_peak = np.clip(-b[concave] / (2.0 * c[concave]), -300.0, 300.0)
    inside = np.zeros_like(c, dtype=bool)
    inside[concave] = (x_peak >= x.min()) & (x_peak <= x.max())
    out: dict[str, Any] = {
        "p_concave": _r(float(np.mean(concave)), 3),
        "p_inside_observed": _r(float(np.mean(inside)), 3),
        "cost": None,
        "cost_interval": _sig_interval(10.0**x_peak) if x_peak.size else None,
    }
    if params[2] < 0:
        out["cost"] = _sig(10.0 ** min(-params[1] / (2.0 * params[2]), 300.0))
    return out


def _saturation(
    form: str,
    params: np.ndarray,
    boot_params: np.ndarray,
    x: np.ndarray,
    x_ref: float,
    max_cost: float,
) -> dict[str, Any]:
    """The cost at which ``FRACTION`` of the gain from the cheapest configuration to the
    asymptote is reached, the gain itself, and how much of it the costliest one realises."""
    x_hit = laws.x_at_fraction(form, params, x_ref, FRACTION)[0]
    x_hits = laws.x_at_fraction(form, boot_params, x_ref, FRACTION)
    upper = laws.FORMS[form].parameters.index("E_inf")
    ends = np.array([x_ref, float(x.max())])
    fitted = laws.predict(form, params, ends, x_ref)[0]
    fitted_boot = laws.predict(form, boot_params, ends, x_ref)
    gain = params[upper] - fitted[0]
    gains = boot_params[:, upper] - fitted_boot[:, 0]
    realised = (fitted_boot[:, 1] - fitted_boot[:, 0]) / gains
    beyond = x_hits > x.max()
    return {
        "cost": _sig(10.0**x_hit),
        "cost_interval": _sig_interval(10.0**x_hits),
        "beyond_observed": bool(x_hit > x.max()),
        "p_beyond_observed": _r(float(np.mean(beyond)), 3),
        "max_observed_cost": _sig(max_cost),
        "gain_to_asymptote": _r(gain),
        "gain_interval": _interval(gains),
        "realised_at_costliest": _r((fitted[1] - fitted[0]) / gain, 3),
        "realised_interval": _interval(realised, 3),
    }


def _steps(
    depth_steps: list[dict[str, Any]],
    cost: Callable[[str], float],
    point: Mapping[str, laws.Fits],
    reps: Mapping[str, laws.Fits],
    x_ref: float,
) -> list[dict[str, Any]]:
    """E14's adjacent depth steps per doubling of cost, beside each law's secant."""
    out = []
    for step in depth_steps:
        lo, hi = step["from"], step["to"]
        doublings = math.log2(cost(hi) / cost(lo))
        entry: dict[str, Any] = {
            "from": lo,
            "to": hi,
            "cost_ratio": _r(cost(hi) / cost(lo), 2),
            "doublings": _r(doublings, 3),
            "elo_gain": step["elo_gain"],
            "interval": step["interval"],
            "observed": None,
            "fitted": {},
        }
        if abs(doublings) >= MIN_DOUBLINGS:
            entry["observed"] = {
                "per_doubling": _r(step["elo_gain"] / doublings),
                "interval": sorted(_r(v / doublings) for v in step["interval"]),
            }
            ends = np.log10([cost(lo), cost(hi)])
            for f, fits in point.items():
                secant = np.diff(laws.predict(f, fits.params, ends, x_ref), axis=1)[0, 0]
                band = np.diff(laws.predict(f, reps[f].params, ends, x_ref), axis=1)[:, 0]
                entry["fitted"][f] = {
                    "per_doubling": _r(secant / doublings),
                    "interval": _interval(band / doublings),
                }
        out.append(entry)
    return out


# Rendering ----------------------------------------------------------------------------------


def _num(value: float) -> str:
    """Plain below 100 000; three significant figures in scientific notation above."""
    return f"{value:.3g}" if abs(value) >= 1e5 else f"{value:g}"


def _ci(value: float | None, interval: Sequence[float] | None) -> str:
    if value is None:
        return "—"
    if interval is None:
        return _num(value)
    return f"{_num(value)} [{_num(interval[0])}, {_num(interval[1])}]"


def _ordered(entries: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """Per-form entries in the canonical order of ``forms.FORMS``; the receipt is written
    with sorted keys, so its own order is alphabetical."""
    return [(f, entries[f]) for f in laws.FORMS if f in entries]


def _short(name: str) -> str:
    return name.removeprefix("gnn-")


def _parameters(form: str, entry: dict[str, Any]) -> str:
    p, iv = entry["parameters"], entry["intervals"]
    parts = [f"{name} {_ci(p[name], iv[name])}" for name in laws.FORMS[form].parameters]
    if form == "power":
        parts[1] = parts[1].replace("G ", "G (gain from the cheapest) ", 1)
    if form == "logistic":
        parts[3] += f" (N = {_sig(10.0 ** p['x0'], 3):g})"
    if form == "quadratic" and entry["peak"]["cost"] is not None:
        peak = entry["peak"]
        parts.append(
            f"peak at N = {_ci(peak['cost'], peak['cost_interval'])} "
            f"(P(c < 0) {peak['p_concave']:g}; P(peak inside the observed range) "
            f"{peak['p_inside_observed']:g})"
        )
    return "; ".join(parts)


def _ends(loo: dict[str, Any]) -> str:
    return "; ".join(
        f"{_short(e['player'])} "
        + ("unidentified (refit on a search bound)" if e["error"] is None else f"{e['error']:g}")
        for e in loo["ends"]
    )


def _interior(loo: dict[str, Any]) -> str:
    worst = loo["worst_interior"]
    if worst is None:
        return "—"
    return f"{loo['rmse_interior']:g} ({_short(worst['player'])} {worst['error']:g})"


def _comparison(block: Result) -> list[str]:
    rows = []
    for f, e in _ordered(block["forms"]):
        rows.append(
            [
                laws.FORMS[f].label,
                e["k"],
                e["chi2"],
                e["chi2_per_dof"],
                e["delta_aicc"],
                e["akaike_weight"],
                e["akaike_weight_full_covariance"],
                e["selected_fraction"],
                _interior(e["loo"]),
                _ends(e["loo"]),
            ]
        )
    return table(
        [
            "Form",
            "k",
            "χ²",
            "χ²/dof",
            "ΔAICc",
            "Akaike weight",
            "Weight, full covariance",
            "Selected in replicates",
            "LOO RMSE, interior (worst point), Elo",
            "LOO error at the ends, Elo",
        ],
        rows,
        "lrrrrrrrll",
    )


def _saturation_text(block: Result, unit: str) -> str:
    forms = block["forms"]
    best = block["best_saturating"]
    other = next(f for f in laws.SATURATING if f != best)
    s, so = forms[best]["saturation"], forms[other]["saturation"]
    upper = forms[best]["parameters"]["E_inf"], forms[best]["intervals"]["E_inf"]
    if s["beyond_observed"]:
        where = "beyond the observed range, so it is an extrapolation"
    elif s["p_beyond_observed"] > 0.025:
        where = (
            "inside the observed range at the point estimate, but "
            f"{s['p_beyond_observed']:.1%} of replicates put it beyond the costliest "
            "configuration, so the upper part of the interval is an extrapolation"
        )
    else:
        where = "inside the observed range in at least 97.5% of replicates"
    return (
        f"Best saturating form: {laws.FORMS[best].label} (Akaike weight "
        f"{forms[best]['akaike_weight']:g}; {laws.FORMS[other].label} "
        f"{forms[other]['akaike_weight']:g}). It gains "
        f"{_ci(s['gain_to_asymptote'], s['gain_interval'])} Elo from {block['cheapest']} to its "
        f"asymptote E_inf = {_ci(*upper)}; {FRACTION:.0%} of that gain is reached at "
        f"{_ci(s['cost'], s['cost_interval'])} {unit}, {where} (costliest configuration: "
        f"{_num(s['max_observed_cost'])}). The costliest configuration realises "
        f"{_ci(s['realised_at_costliest'], s['realised_interval'])} of the fitted gain. "
        f"The {laws.FORMS[other].label} puts the {FRACTION:.0%} point at "
        f"{_ci(so['cost'], so['cost_interval'])}."
    )


def render(result: Result) -> list[str]:
    src = result["source"]
    lines = [
        f"Laws of internal Elo against x = log10(cost per move), fitted to E14's joint ratings "
        f"({src['joint_games']} games, commit `{src.get('e14_commit', 'unknown')}`) with "
        f"inverse bootstrap-variance weights. Noise model: {result['noise_model']}. Every form "
        f"is refitted on each of {src['replicates']} bootstrap replicates for the intervals and "
        "for the share of replicates in which it has the lowest AICc. The full-covariance "
        "weight repeats the comparison with the bootstrap covariance of the ratings "
        "(generalised least squares). Interior leave-one-out errors are pooled as a weighted "
        "RMSE; leaving out the cheapest or costliest configuration makes prediction an "
        "extrapolation, so the ends are listed separately. A saturating exponential in x is "
        "the power law in N (alpha = r / ln 10).",
        "",
        *table(
            ["Form", "Law"],
            [[f["label"], f"`{f['formula']}`"] for _, f in _ordered(result["forms"])],
            "ll",
        ),
    ]
    ev = result["evaluations"]
    sets = [s for s in SET_TITLES if s in ev]
    for name in sets:
        block = ev[name]
        lines += [
            "",
            f"**{SET_TITLES[name]}** ({block['n']} configurations from {block['cheapest']} at "
            f"{block['cost_range'][0]:g} to {block['costliest']} at {block['cost_range'][1]:g} "
            "positions per move; mean correlation between their bootstrap ratings "
            f"{block['mean_rating_correlation']:g}):",
            "",
            *_comparison(block),
            "",
            *table(
                ["Form", "Parameters, 95% bootstrap interval", "Replicates on a search bound"],
                [
                    [laws.FORMS[f].label, _parameters(f, e), e["at_bound_fraction"]]
                    for f, e in _ordered(block["forms"])
                ],
                "llr",
            ),
            "",
            f"Highest Akaike weight: {laws.FORMS[block['best']].label} "
            f"({block['best_weight']:g}); most often selected across replicates: "
            f"{laws.FORMS[block['most_selected']].label} ({block['most_selected_fraction']:g}). "
            + _saturation_text(block, "positions per move"),
        ]
    if sets:
        first = ev[sets[0]]["forms"]["linear"]["per_doubling"]
        header = ["Configurations", "Form"] + [
            f"{_short(p)} ({v['cost']:g})" for p, v in first.items()
        ]
        rows: list[list[object]] = []
        for name in sets:
            for f, e in _ordered(ev[name]["forms"]):
                values = [_ci(v["value"], v["interval"]) for v in e["per_doubling"].values()]
                rows.append([name, laws.FORMS[f].label, *values])
        lines += [
            "",
            "Marginal Elo per doubling of positions evaluated (the derivative of each law times "
            "log10 2) at the depth family's measured cost per move, with 95% bootstrap "
            "intervals:",
            "",
            *table(header, rows, "ll" + "l" * (len(header) - 2)),
        ]
        rows = []
        for name in sets:
            for step in ev[name]["steps"]:
                obs = step["observed"]
                rows.append(
                    [
                        name,
                        f"{_short(step['from'])} → {_short(step['to'])}",
                        step["cost_ratio"],
                        "—" if obs is None else _ci(obs["per_doubling"], obs["interval"]),
                    ]
                    + [
                        _ci(step["fitted"][f]["per_doubling"], step["fitted"][f]["interval"])
                        if f in step["fitted"]
                        else "—"
                        for f in laws.FORMS
                    ]
                )
        if rows:
            lines += [
                "",
                "E14's adjacent depth steps per doubling of positions evaluated (observed: the "
                "paired bootstrap interval of the gain divided by the doublings), beside each "
                "law's average slope over the same step. A step whose cost changes by less than "
                "√2 is not expressed per doubling, as in E14:",
                "",
                *table(
                    ["Configurations", "Step", "Cost ratio", "Observed"]
                    + [f.label for f in laws.FORMS.values()],
                    rows,
                    "llrlllll",
                ),
            ]
    wall = result.get("seconds", {})
    rows = []
    for name in sets:
        if name not in wall:
            continue
        for f in laws.FORMS:
            e, w = ev[name]["forms"][f], wall[name]["forms"][f]
            key = {"linear": "slope", "quadratic": "c", "power": "alpha", "logistic": "k"}[f]
            rows.append(
                [
                    name,
                    laws.FORMS[f].label,
                    e["akaike_weight"],
                    w["akaike_weight"],
                    e["selected_fraction"],
                    w["selected_fraction"],
                    f"{key} {_ci(w['parameters'][key], w['intervals'][key])}",
                ]
            )
    if rows:
        lines += [
            "",
            "Robustness: the same laws against wall seconds per move. Wall time depends on the "
            "machine and its load during the tournament; positions evaluated do not.",
            "",
            *table(
                [
                    "Configurations",
                    "Form",
                    "Weight (positions)",
                    "Weight (seconds)",
                    "Selected (positions)",
                    "Selected (seconds)",
                    "Key parameter against seconds",
                ],
                rows,
                "llrrrrl",
            ),
        ]
        for name in sets:
            if name in wall:
                lines += ["", f"{name}, against seconds: " + _saturation_text(wall[name], "s")]
    lines += [
        "",
        "Ratings are internal to the tournament pool (random mover = 0), not FIDE Elo. See "
        "docs/scaling.md for the method and its limitations.",
    ]
    return lines


EXPERIMENT = Experiment("E15", "Functional form of strength scaling", run, render, order=15)
