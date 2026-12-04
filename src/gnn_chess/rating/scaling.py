"""Scaling fits: Elo against compute (weighted least squares, bootstrap slopes)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def wls(x: FloatArray, y: FloatArray, w: FloatArray) -> tuple[float, float]:
    """Weighted least squares line; returns (intercept, slope)."""
    design = np.stack([np.ones_like(x), x], axis=1)
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
    return float(coef[0]), float(coef[1])


def fit_scaling(
    x: Sequence[float], elo_point: Sequence[float], elo_boot: NDArray[np.float64]
) -> dict[str, Any]:
    """Fit ``Elo = a + b x``; weights from bootstrap variances; slope interval by bootstrap.

    ``elo_boot`` has shape (samples, len(x)): the bootstrap ratings of the
    same players, so the slope interval carries the rating uncertainty.
    """
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(elo_point, dtype=np.float64)
    var = np.var(elo_boot, axis=0)
    w = 1.0 / np.maximum(var, 1.0)
    a, b = wls(xs, ys, w)
    slopes = np.array([wls(xs, row, w)[1] for row in elo_boot])
    intercepts = np.array([wls(xs, row, w)[0] for row in elo_boot])
    low, high = np.percentile(slopes, [2.5, 97.5])
    residual = ys - (a + b * xs)

    def r(x: float) -> float:
        return round(float(x), 2) + 0.0

    return {
        "intercept": r(a),
        "slope": r(b),
        "slope_low": r(low),
        "slope_high": r(high),
        "intercept_low": r(np.percentile(intercepts, 2.5)),
        "intercept_high": r(np.percentile(intercepts, 97.5)),
        "weighted_rmse": r(np.sqrt(np.sum(w * residual**2) / np.sum(w))),
        "points": len(xs),
    }


def marginal_steps(
    names: Sequence[str],
    elo_point: Mapping[str, float],
    elo_boot: Mapping[str, Sequence[float]],
    cost: Mapping[str, float],
) -> list[dict[str, Any]]:
    """Rating gain of each consecutive player in ``names`` over the previous one.

    Each step reports the point gain, its 95% bootstrap interval (replicates are
    aligned across players, so differences are paired), the bootstrap
    probability that the gain is positive (ties half), the cost ratio, the gain
    per doubling of cost with its interval, and the probability that this step's
    gain per doubling is smaller than the first step's (a direct test of
    diminishing returns).
    """

    def r(x: float) -> float:
        return round(float(x), 1) + 0.0

    out: list[dict[str, Any]] = []
    first: FloatArray | None = None
    for lower, upper in pairwise(names):
        diff = np.asarray(elo_boot[upper], dtype=np.float64) - np.asarray(
            elo_boot[lower], dtype=np.float64
        )
        ratio = float(cost[upper]) / max(float(cost[lower]), 1e-12)
        doublings = math.log2(ratio) if ratio > 1.0 else float("nan")
        per_doubling = diff / doublings
        step: dict[str, Any] = {
            "from": lower,
            "to": upper,
            "gain": r(elo_point[upper] - elo_point[lower]),
            "gain_low": r(np.percentile(diff, 2.5)),
            "gain_high": r(np.percentile(diff, 97.5)),
            "p_gain_positive": round(float(np.mean(diff > 0) + 0.5 * np.mean(diff == 0)), 3),
            "cost_ratio": round(ratio, 2),
        }
        if math.isfinite(doublings):
            step["gain_per_doubling"] = r((elo_point[upper] - elo_point[lower]) / doublings)
            step["gain_per_doubling_interval"] = [
                r(np.percentile(per_doubling, 2.5)),
                r(np.percentile(per_doubling, 97.5)),
            ]
            if first is None:
                first = per_doubling
            else:
                step["p_smaller_than_first_step"] = round(float(np.mean(per_doubling < first)), 3)
        out.append(step)
    return out
