"""Maximum-likelihood opponent precision (beta) under the legal-move softmax.

For a type with feature weights ``w`` the move likelihood is
``P(a) = softmax_a(beta * u_a . w)`` over the legal moves (SPEC §10.2). The log
likelihood is concave in ``beta`` (its derivative ``sum_t (v_chosen - E_beta[v])``
is non-increasing), so the maximiser on the declared bounds is found by
bisection on the derivative. Intervals come from a cluster bootstrap that
resamples whole games, because moves within one game are not independent.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gnn_chess.learn.corpus import MoveRecord

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class _Prepared:
    """Values padded to ``[moves, max legal]`` (padding is ``-inf``) with the choices."""

    values: FloatArray
    mask: NDArray[np.bool_]
    chosen: NDArray[np.int64]
    games: NDArray[np.int64]

    def subset(self, index: NDArray[np.int64]) -> _Prepared:
        return _Prepared(
            self.values[index], self.mask[index], self.chosen[index], self.games[index]
        )


def _prepare(records: Sequence[MoveRecord], weights: FloatArray) -> _Prepared:
    width = max(len(r.utilities) for r in records)
    values = np.zeros((len(records), width))
    mask = np.zeros((len(records), width), dtype=bool)
    for i, record in enumerate(records):
        v = record.utilities @ weights
        values[i, : len(v)] = v
        mask[i, : len(v)] = True
    chosen = np.array([r.chosen for r in records], dtype=np.int64)
    games = np.array([r.game for r in records], dtype=np.int64)
    return _Prepared(values, mask, chosen, games)


def _softmax_rows(data: _Prepared, beta: float) -> FloatArray:
    z = np.where(data.mask, beta * data.values, -np.inf)
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    result: FloatArray = p / p.sum(axis=1, keepdims=True)
    return result


def _score(data: _Prepared, beta: float) -> tuple[float, float]:
    """Derivative of the log likelihood and the observed information at ``beta``."""
    p = _softmax_rows(data, beta)
    v = np.where(data.mask, data.values, 0.0)
    mean = (p * v).sum(axis=1)
    picked = v[np.arange(len(v)), data.chosen]
    variance = (p * (v - mean[:, None]) ** 2).sum(axis=1)
    return float((picked - mean).sum()), float(variance.sum())


def _log_likelihood(data: _Prepared, beta: float) -> float:
    z = np.where(data.mask, beta * data.values, -np.inf)
    top = z.max(axis=1)
    lse = top + np.log(np.exp(z - top[:, None]).sum(axis=1))
    return float((z[np.arange(len(z)), data.chosen] - lse).sum())


def log_likelihood(records: Sequence[MoveRecord], weights: FloatArray, beta: float) -> float:
    return _log_likelihood(_prepare(records, weights), beta)


@dataclass(frozen=True)
class BetaFit:
    beta: float
    log_likelihood: float
    standard_error: float | None
    moves: int
    games: int
    at_bound: bool


def _fit(data: _Prepared, bounds: tuple[float, float]) -> BetaFit:
    low, high = bounds
    if _score(data, low)[0] <= 0:
        beta, at_bound = low, True
    elif _score(data, high)[0] >= 0:
        beta, at_bound = high, True
    else:
        a, b = low, high
        for _ in range(60):
            mid = 0.5 * (a + b)
            if _score(data, mid)[0] > 0:
                a = mid
            else:
                b = mid
        beta, at_bound = 0.5 * (a + b), False
    _, info = _score(data, beta)
    se = float(1.0 / np.sqrt(info)) if info > 0 and not at_bound else None
    return BetaFit(
        beta=float(beta),
        log_likelihood=_log_likelihood(data, beta),
        standard_error=se,
        moves=len(data.chosen),
        games=len(set(data.games.tolist())),
        at_bound=at_bound,
    )


def fit_beta(
    records: Sequence[MoveRecord], weights: FloatArray, bounds: tuple[float, float]
) -> BetaFit:
    """MLE of beta for fixed feature weights, by bisection on the score."""
    if not records:
        raise ValueError("no move records to fit")
    return _fit(_prepare(records, weights), bounds)


def bootstrap_interval(
    records: Sequence[MoveRecord],
    weights: FloatArray,
    bounds: tuple[float, float],
    *,
    samples: int,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of beta from a game-level (cluster) bootstrap."""
    data = _prepare(records, weights)
    games = sorted(set(data.games.tolist()))
    rows = {g: np.flatnonzero(data.games == g) for g in games}
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        index = np.concatenate([rows[g] for g in rng.choices(games, k=len(games))])
        estimates.append(_fit(data.subset(index), bounds).beta)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(estimates, [tail, 1.0 - tail])
    return float(lo), float(hi)


@dataclass(frozen=True)
class TypeFit:
    name: str
    fit: BetaFit
    interval: tuple[float, float] | None


def fit_types(
    records: Sequence[MoveRecord],
    names: Sequence[str],
    weights: FloatArray,
    bounds: tuple[float, float],
    *,
    bootstrap_samples: int = 0,
    seed: int = 0,
) -> list[TypeFit]:
    """Fit beta for every declared type; the best type has the largest likelihood."""
    out = []
    for k, name in enumerate(names):
        w = weights[k]
        fit = fit_beta(records, w, bounds)
        interval = (
            bootstrap_interval(records, w, bounds, samples=bootstrap_samples, seed=seed)
            if bootstrap_samples and np.any(w)
            else None
        )
        out.append(TypeFit(name, fit, interval))
    return out


def type_posterior(fits: Sequence[TypeFit], prior: FloatArray | None = None) -> FloatArray:
    """Posterior over types from the maximised likelihoods (profile likelihood, BIC-corrected)."""
    k = len(fits)
    prior = np.full(k, 1.0 / k) if prior is None else prior
    # One free parameter (beta) per type except a zero-weight (uniform) type.
    penalties = np.array([0.0 if f.fit.at_bound and f.fit.beta == 0 else 0.5 for f in fits])
    moves = max(f.fit.moves for f in fits)
    scores = np.array([f.fit.log_likelihood for f in fits]) - penalties * np.log(max(moves, 1))
    scores += np.log(prior)
    scores -= scores.max()
    weights = np.exp(scores)
    result: FloatArray = weights / weights.sum()
    return result


def fit_conditional_logit(
    records: Sequence[MoveRecord], *, ridge: float = 1e-3, iterations: int = 50
) -> FloatArray:
    """Free linear utility ``theta`` (all feature weights, beta absorbed) by Newton's method."""
    dim = records[0].utilities.shape[1]
    theta = np.zeros(dim)
    for _ in range(iterations):
        grad = -ridge * theta
        hess = -ridge * np.eye(dim)
        for r in records:
            z = r.utilities @ theta
            p = np.exp(z - z.max())
            p /= p.sum()
            mean = p @ r.utilities
            grad += r.utilities[r.chosen] - mean
            centred = r.utilities - mean
            hess -= (centred * p[:, None]).T @ centred
        step = np.linalg.solve(hess, grad)
        theta = theta - step
        if float(np.abs(step).max()) < 1e-9:
            break
    return theta
