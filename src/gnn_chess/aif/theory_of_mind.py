"""M11: an opponent type that is itself an active inference agent (depth k = 1).

The ``mirror`` type's reply likelihood is ``softmax(-beta * G1)`` where ``G1`` is
the one-ply expected cost the mover would assign to each reply using this
agent's own evaluation and preferences (outcome forecast plus evaluation
readout), seen from the mover's side. It is computed from the same feature
vectors as the Boltzmann types, so it plugs into the planner unchanged.
Terminal replies (mate, stalemate) are scored by their features, like the
other types: the mirror does not look for mates beyond its evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from gnn_chess.aif.efe import log_softmax, softmax
from gnn_chess.aif.opponent import OpponentTypes
from gnn_chess.oracle.board import WHITE

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class MirrorOpponentTypes(OpponentTypes):
    """Opponent types where flagged types are one-ply EFE agents (theory of mind)."""

    mirror: tuple[bool, ...] = ()
    C_out: FloatArray = field(default_factory=lambda: np.zeros(3))
    eval_bins: FloatArray = field(default_factory=lambda: np.array([-1.0, 1.0]))
    C_eval: FloatArray = field(default_factory=lambda: np.zeros(2))
    k_eval: float = 0.6
    draw_band: float = 0.5

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.mirror) != self.size:
            raise ValueError("mirror flags must cover every opponent type")

    def one_ply_cost(self, reply_features: FloatArray, mover: int, k: int) -> FloatArray:
        """``G1`` of each reply for type ``k`` from the mover's side."""
        sign = 1.0 if mover == WHITE else -1.0
        e = sign * (reply_features @ self.weights[k])
        p_win = 1.0 / (1.0 + np.exp(-self.k_eval * (e - self.draw_band)))
        p_loss = 1.0 / (1.0 + np.exp(-self.k_eval * (-e - self.draw_band)))
        p_draw = np.clip(1.0 - p_win - p_loss, 0.0, 1.0)
        out_cost = -log_softmax(self.C_out)
        eval_cost = -log_softmax(self.C_eval)
        readout = np.interp(
            np.clip(e, self.eval_bins[0], self.eval_bins[-1]), self.eval_bins, eval_cost
        )
        cost: FloatArray = np.asarray(
            p_loss * out_cost[0] + p_draw * out_cost[1] + p_win * out_cost[2] + readout,
            dtype=np.float64,
        )
        return cost

    def likelihood(self, reply_features: FloatArray, mover: int) -> FloatArray:
        base = super().likelihood(reply_features, mover)
        for k, is_mirror in enumerate(self.mirror):
            if is_mirror:
                base[k] = softmax(-self.beta[k] * self.one_ply_cost(reply_features, mover, k))
        return base
