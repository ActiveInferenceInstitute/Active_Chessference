"""Bradley-Terry ratings on the Elo scale, with bootstrap intervals.

The model is ``P(i scores against j) = 1 / (1 + 10^((R_j - R_i) / 400))`` with
draws counted as half points (Bradley and Terry 1952; on the Elo scale). It is
fitted by Hunter's (2004) MM iteration on the strengths ``g_i = 10^(R_i/400)``:
``g_i <- S_i / sum_j n_ij / (g_i + g_j)`` with ``S_i`` the total score.

Each scheduled pairing also receives ``prior_draws`` virtual drawn games, a
declared regulariser (as in BayesElo-style priors) that keeps ratings finite
when a player wins or loses every game. Ratings are anchored with one named
player at 0. These are internal ratings in this player pool, not FIDE Elo.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Ratings:
    players: tuple[str, ...]
    elo: FloatArray
    games: NDArray[np.int64]
    score: FloatArray

    def as_dict(self) -> dict[str, float]:
        return {p: float(r) for p, r in zip(self.players, self.elo, strict=True)}


def _tables(
    records: Sequence[dict[str, Any]], players: Sequence[str], prior_draws: float
) -> tuple[FloatArray, FloatArray]:
    index = {p: i for i, p in enumerate(players)}
    n = np.zeros((len(players), len(players)))
    wins = np.zeros_like(n)  # wins[i, j]: score of i against j
    for r in records:
        i, j = index[r["white"]], index[r["black"]]
        s = float(r["white_score"])
        n[i, j] += 1
        n[j, i] += 1
        wins[i, j] += s
        wins[j, i] += 1 - s
    pairs = n > 0
    n = n + prior_draws * pairs
    wins = wins + 0.5 * prior_draws * pairs
    return n, wins


def fit(
    records: Sequence[dict[str, Any]],
    players: Sequence[str],
    *,
    anchor: str,
    prior_draws: float = 1.0,
    iterations: int = 5000,
    tol: float = 1e-10,
) -> Ratings:
    """Maximum-likelihood ratings (MM iteration), anchored at ``anchor`` = 0."""
    n, wins = _tables(records, players, prior_draws)
    score = wins.sum(axis=1)
    actual = _tables(records, players, 0.0)[1].sum(axis=1)
    g = np.ones(len(players))
    for _ in range(iterations):
        denom = (n / (g[:, None] + g[None, :])).sum(axis=1)
        new = np.where(denom > 0, score / np.maximum(denom, 1e-300), g)
        new = new / np.exp(np.mean(np.log(new)))
        if np.max(np.abs(np.log(new) - np.log(g))) < tol:
            g = new
            break
        g = new
    elo = 400.0 * np.log10(g)
    elo = elo - elo[list(players).index(anchor)]
    counts = np.zeros(len(players), dtype=np.int64)
    for r in records:
        counts[list(players).index(r["white"])] += 1
        counts[list(players).index(r["black"])] += 1
    return Ratings(tuple(players), elo, counts, actual)


def expected_score(ratings: Ratings) -> FloatArray:
    d = ratings.elo[None, :] - ratings.elo[:, None]
    result: FloatArray = 1.0 / (1.0 + 10.0 ** (d / 400.0))
    return result


def observed_scores(
    records: Sequence[dict[str, Any]], players: Sequence[str]
) -> tuple[FloatArray, NDArray[np.int64]]:
    """Observed mean score of row player against column player, and game counts."""
    n, wins = _tables(records, players, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, wins / np.maximum(n, 1), np.nan)
    return mean, n.astype(np.int64)


def bootstrap(
    records: Sequence[dict[str, Any]],
    players: Sequence[str],
    *,
    anchor: str,
    samples: int = 1000,
    seed: int = 0,
    prior_draws: float = 1.0,
) -> FloatArray:
    """Ratings refitted on games resampled with replacement within each pairing."""
    rng = np.random.default_rng(seed)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        key = tuple(sorted((str(r["white"]), str(r["black"]))))
        groups.setdefault(key, []).append(r)  # type: ignore[arg-type]
    keys = sorted(groups)
    out = np.zeros((samples, len(players)))
    for b in range(samples):
        resampled: list[dict[str, Any]] = []
        for key in keys:
            group = groups[key]
            picks = rng.integers(0, len(group), size=len(group))
            resampled.extend(group[k] for k in picks)
        out[b] = fit(
            resampled, players, anchor=anchor, prior_draws=prior_draws, iterations=2000, tol=1e-8
        ).elo
    return out


def summarise(
    records: Sequence[dict[str, Any]],
    players: Sequence[str],
    *,
    anchor: str,
    samples: int,
    seed: int = 0,
    prior_draws: float = 1.0,
) -> dict[str, Any]:
    """Point ratings, 95% percentile intervals, ranks, adjacent LOS and the score matrix."""
    point = fit(records, players, anchor=anchor, prior_draws=prior_draws)
    boot = bootstrap(
        records, players, anchor=anchor, samples=samples, seed=seed, prior_draws=prior_draws
    )
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    order = np.argsort(-point.elo, kind="stable")
    table = []
    for rank, i in enumerate(order, 1):
        entry = {
            "rank": rank,
            "player": players[i],
            "elo": round(float(point.elo[i]), 1) + 0.0,
            "low": round(float(low[i]), 1) + 0.0,
            "high": round(float(high[i]), 1) + 0.0,
            "games": int(point.games[i]),
            "score": round(float(point.score[i]), 2),
        }
        if rank < len(order):
            nxt = order[rank]
            # ties count half, so two indistinguishable players get 0.5
            above = np.mean(boot[:, i] > boot[:, nxt]) + 0.5 * np.mean(boot[:, i] == boot[:, nxt])
            entry["los_vs_next"] = round(float(above), 3)
        table.append(entry)
    observed, counts = observed_scores(records, players)
    return {
        "anchor": anchor,
        "prior_draws_per_pairing": prior_draws,
        "bootstrap_samples": samples,
        "ratings": table,
        "players": list(players),
        "observed_score": [
            [None if np.isnan(x) else round(float(x), 3) for x in row] for row in observed
        ],
        "games_matrix": counts.tolist(),
        "bootstrap_elo": {
            p: [round(float(x), 2) for x in boot[:, k]] for k, p in enumerate(players)
        },
    }
