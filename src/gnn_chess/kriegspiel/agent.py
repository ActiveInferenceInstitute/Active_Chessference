"""Expected-free-energy agent for blind KRK (family M9).

For each attempt ``a`` the agent predicts the referee response distribution
``q(r) = sum_s b(s) [respond(a, s) = r]`` and scores

``G(a) = sum_r q(r) cost_r(a) - I(square ; r | a)``

where ``I = H(q)`` because the referee is deterministic given the square, and
``cost_r`` is the expected negative log preference of the observations that
follow: the response itself, the announcement after Black's predicted move,
and two layered confinement readouts (the area of the rook-bounded box that
holds the king, and the distance between the kings). An attempt is never
repeated within a turn and an attempt known to be illegal is never tried.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from gnn_chess.aif.efe import entropy, log_softmax
from gnn_chess.kriegspiel.belief import (
    correct,
    predict,
    response_distribution,
    response_map,
)
from gnn_chess.kriegspiel.rules import (
    CAPTURED,
    Announcement,
    Attempt,
    Response,
    apply,
    attempts,
    chebyshev,
)

FloatArray = NDArray[np.float64]


def box_area(wk: int, wr: int, bk: int) -> int:
    """Squares in the rook-bounded rectangle that holds the king (64 if no rook)."""
    if wr == CAPTURED:
        return 64
    rf, rr, kf, kr = wr & 7, wr >> 3, bk & 7, bk >> 3
    files = rf if kf < rf else 7 - rf if kf > rf else 8
    ranks = rr if kr < rr else 7 - rr if kr > rr else 8
    return files * ranks


@dataclass(frozen=True)
class KriegspielParams:
    """Numeric content of the M9 GNN document."""

    C_response: FloatArray
    C_announcement: FloatArray
    C_area: FloatArray  # indexed by box area 0..64
    C_distance: FloatArray  # indexed by king distance 0..7
    p_capture: float
    max_attempts: int = 64
    include_epistemic: bool = True

    def __post_init__(self) -> None:
        if self.C_response.shape != (len(Response),):
            raise ValueError("C_response must cover every referee response")
        if self.C_announcement.shape != (len(Announcement),):
            raise ValueError("C_announcement must cover every announcement")
        if self.C_area.shape != (65,) or self.C_distance.shape != (8,):
            raise ValueError("confinement preferences must cover areas 0..64 and distances 0..7")
        if not 0.0 <= self.p_capture < 1.0:
            raise ValueError("p_capture must be in [0, 1) so every legal move keeps support")


@dataclass(frozen=True)
class AttemptEvaluation:
    attempt: Attempt
    G: float
    expected_cost: float
    epistemic: float
    p_illegal: float
    responses: FloatArray


@dataclass
class KriegspielAgent:
    """Belief-tracking EFE agent; ``include_epistemic=False`` is the ablation."""

    params: KriegspielParams
    name: str = "efe"
    _resp: FloatArray = field(init=False, repr=False)
    _ann: FloatArray = field(init=False, repr=False)
    _area: FloatArray = field(init=False, repr=False)
    _dist: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._resp = -log_softmax(self.params.C_response)
        self._ann = -log_softmax(self.params.C_announcement)
        self._area = -log_softmax(self.params.C_area)
        self._dist = -log_softmax(self.params.C_distance)

    def confinement_cost(self, wk: int, wr: int, belief: FloatArray) -> float:
        cost = 0.0
        for s in np.flatnonzero(belief > 0):
            cost += belief[s] * (
                self._area[box_area(wk, wr, int(s))] + self._dist[chebyshev(wk, int(s))]
            )
        return float(cost)

    def _branch_cost(
        self, attempt: Attempt, wk: int, wr: int, response: Response, branch: FloatArray
    ) -> float:
        base = float(self._resp[response])
        if response == Response.ILLEGAL:
            return base + self.confinement_cost(wk, wr, branch)
        nwk, nwr = apply(attempt, wk, wr)
        if response == Response.CHECKMATE:
            return base + float(self._area[0] + self._dist[1])
        if response == Response.STALEMATE:
            return base + self.confinement_cost(nwk, nwr, branch)
        after, p_cap = predict(branch, nwk, nwr, self.params.p_capture)
        cost = base + p_cap * float(
            self._ann[Announcement.ROOK_CAPTURED] + self._area[64] + self._dist[7]
        )
        if p_cap < 1.0:
            cost += (1.0 - p_cap) * (
                float(self._ann[Announcement.SILENT]) + self.confinement_cost(nwk, nwr, after)
            )
        return cost

    def evaluate(
        self, wk: int, wr: int, belief: FloatArray, tried: set[Attempt] | None = None
    ) -> list[AttemptEvaluation]:
        """EFE of every attempt not yet tried and not known to be illegal."""
        out = []
        for attempt in attempts(wk, wr):
            if tried and attempt in tried:
                continue
            responses = response_map(attempt, wk, wr, belief)
            q = response_distribution(responses, belief)
            if q[Response.ILLEGAL] >= 1.0 - 1e-12:
                continue
            cost = 0.0
            for r in Response:
                if q[r] > 0:
                    cost += q[r] * self._branch_cost(
                        attempt, wk, wr, r, correct(belief, responses, r)
                    )
            info = entropy(q)
            g = cost - (info if self.params.include_epistemic else 0.0)
            out.append(AttemptEvaluation(attempt, g, cost, info, float(q[Response.ILLEGAL]), q))
        out.sort(key=lambda e: (e.G, e.attempt.uci()))
        return out

    def choose(self, wk: int, wr: int, belief: FloatArray, tried: set[Attempt]) -> Attempt:
        evaluations = self.evaluate(wk, wr, belief, tried)
        if not evaluations:
            raise RuntimeError("no admissible attempt")
        return evaluations[0].attempt


@dataclass
class RandomAttemptAgent:
    """Baseline: uniform over untried attempts that are not known to be illegal."""

    seed: int = 0
    name: str = "random"
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def choose(self, wk: int, wr: int, belief: FloatArray, tried: set[Attempt]) -> Attempt:
        options = []
        for attempt in attempts(wk, wr):
            if attempt in tried:
                continue
            q = response_distribution(response_map(attempt, wk, wr, belief), belief)
            if q[Response.ILLEGAL] < 1.0 - 1e-12:
                options.append(attempt)
        return self._rng.choice(options)
