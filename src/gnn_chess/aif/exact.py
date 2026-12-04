"""Exact sophisticated-inference planning for enumerated models (M0-M4).

For a fully specified categorical model ``(A_m, B, C_m, E)`` with a single
hidden factor, backward induction over a finite horizon computes, for every
state ``s`` and control ``u``,

``G_tau(u|s) = sum_m [risk_m + ambiguity_m]
+ E_{s'~B(.|s,u)}[sum_u' Q_{tau+1}(u'|s') G_{tau+1}(u'|s')]``

with ``Q_tau(u|s) = softmax(ln E - gamma G_tau(u|s))`` restricted to the legal
controls of ``s``. With fully observed states this is the exact sophisticated
inference recursion (beliefs are point masses), and it is what the M0 agent
uses to act.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gnn_chess.aif.efe import entropy, log_softmax

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ExactPlan:
    """Per-step EFE tables: ``G[tau, s, u]`` and policies ``Q[tau, s, u]``."""

    G: FloatArray
    Q: FloatArray
    risk: FloatArray
    ambiguity: FloatArray
    legal_mask: NDArray[np.bool_]

    def best(self, step: int, state: int) -> int:
        """Most probable legal control (ties broken by lowest slot, i.e. sorted UCI)."""
        q = np.where(self.legal_mask[state], self.Q[step, state], -1.0)
        return int(np.argmax(q))


def plan(
    A: list[FloatArray],
    B: FloatArray,
    C: list[FloatArray],
    E: FloatArray,
    legal_mask: NDArray[np.bool_],
    *,
    horizon: int,
    gamma: float = 16.0,
) -> ExactPlan:
    """Backward induction of the sophisticated EFE over ``horizon`` steps."""
    n_states, _, n_controls = B.shape
    if not np.allclose(B.sum(axis=0), 1.0):
        raise ValueError("B must be column-stochastic over next states")
    for matrix in A:
        if not np.allclose(matrix.sum(axis=0), 1.0):
            raise ValueError("each A must be column-stochastic over observations")
    # Per-step expected cost of landing in s' (risk + ambiguity per modality).
    step_risk = np.zeros((n_states, n_controls))
    step_amb = np.zeros((n_states, n_controls))
    for matrix, prefs in zip(A, C, strict=True):
        log_p = log_softmax(prefs)
        column_h = np.array([entropy(matrix[:, s]) for s in range(n_states)])
        q_o = np.einsum("os,sxu->oxu", matrix, B)  # predictive observations
        with np.errstate(divide="ignore", invalid="ignore"):
            log_q = np.where(q_o > 0, np.log(np.where(q_o > 0, q_o, 1.0)), 0.0)
        step_risk += np.einsum("oxu,oxu->xu", q_o, log_q - log_p[:, None, None])
        step_amb += np.einsum("s,sxu->xu", column_h, B)
    log_e = np.log(np.maximum(E, 1e-300))
    G = np.zeros((horizon, n_states, n_controls))
    Q = np.zeros((horizon, n_states, n_controls))
    value_next = np.zeros(n_states)
    for tau in range(horizon - 1, -1, -1):
        future = np.einsum("s,sxu->xu", value_next, B)
        G[tau] = step_risk + step_amb + future
        logits = np.where(legal_mask, log_e[None, :] - gamma * G[tau], -np.inf)
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        Q[tau] = weights / weights.sum(axis=1, keepdims=True)
        value_next = (Q[tau] * np.where(legal_mask, G[tau], 0.0)).sum(axis=1)
    return ExactPlan(G=G, Q=Q, risk=step_risk, ambiguity=step_amb, legal_mask=legal_mask)
