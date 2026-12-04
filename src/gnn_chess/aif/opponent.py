"""Opponent types and Boltzmann-rational move likelihoods (spec §10).

For an opponent of type ``k`` with precision ``beta_k`` and feature weights
``W_k``, the likelihood of a reply ``a`` from position ``pos`` is

``P(a | pos, k) = softmax_a(beta_k * v_k(pos . a))`` over the legal replies,

where ``v_k`` is the opponent's evaluation (``W_k . features``) from the
opponent's side. ``beta_k = 0`` is the uniform-random legal mover. The
likelihood is computed only over oracle-legal moves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gnn_chess.aif.efe import softmax
from gnn_chess.oracle.board import WHITE

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class OpponentTypes:
    """A finite set of opponent hypotheses (the hidden factor ``opp_type``)."""

    names: tuple[str, ...]
    beta: FloatArray
    weights: FloatArray

    def __post_init__(self) -> None:
        k = len(self.names)
        if self.beta.shape != (k,) or self.weights.ndim != 2 or self.weights.shape[0] != k:
            raise ValueError("opponent type arrays disagree with the type names")
        if np.any(self.beta < 0):
            raise ValueError("opponent precisions must be non-negative")

    @property
    def size(self) -> int:
        return len(self.names)

    def shrunk(self, s: float) -> OpponentTypes:
        """Types with their feature weights shrunk toward the mean by ``s`` (E17).

        ``W_k(s) = (1 - s) W_k + s * mean_j W_j`` over the types with positive
        precision; precisions are unchanged. A zero-precision type (the
        uniform mover) is left as declared because its weights never enter
        its likelihood. ``s = 0`` returns the declared types unchanged and
        ``s = 1`` makes every positive-precision type score replies alike.
        """
        if not 0.0 <= s <= 1.0:
            raise ValueError("shrinkage must lie in [0, 1]")
        if s == 0.0:
            return self
        typed = self.beta > 0
        weights = self.weights.copy()
        if typed.any():
            mean = self.weights[typed].mean(axis=0)
            weights[typed] = (1.0 - s) * self.weights[typed] + s * mean
        return OpponentTypes(self.names, self.beta.copy(), weights)

    def likelihood(self, reply_features: FloatArray, mover: int) -> FloatArray:
        """``L[k, r]``: probability of each legal reply ``r`` under each type.

        ``reply_features[r]`` are the White-side features of the position after
        reply ``r``; ``mover`` is the colour making the reply.
        """
        sign = 1.0 if mover == WHITE else -1.0
        values = sign * (reply_features @ self.weights.T)  # [R, K]
        return np.stack([softmax(self.beta[k] * values[:, k]) for k in range(self.size)])
