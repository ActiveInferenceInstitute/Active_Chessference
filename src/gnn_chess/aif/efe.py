"""Expected free energy primitives (spec §12.4).

For a predictive observation distribution ``q(o)`` under a policy, preferences
``C`` (log, unnormalised) and a likelihood ``A``:

* ``risk = KL(q(o) || softmax(C))``
* ``ambiguity = E_q(s)[H(A[:, s])]``
* ``G = risk + ambiguity - epistemic`` where ``epistemic`` is the expected
  information gain about hidden parameters or types (e.g. the opponent type).

Equivalently ``risk = -pragmatic - H(q(o))`` with ``pragmatic = E_q(o)[ln softmax(C)]``.
Every component is returned separately so a move can be explained (spec §1.3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
EPS = 1e-16


def softmax(x: ArrayLike) -> FloatArray:
    values = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("softmax of an all -inf vector")
    shifted = np.where(finite, values - values[finite].max(), -np.inf)
    weights = np.exp(shifted)
    result: FloatArray = weights / weights.sum()
    return result


def log_softmax(x: ArrayLike) -> FloatArray:
    values = np.asarray(x, dtype=np.float64)
    top = values.max()
    result: FloatArray = values - (top + np.log(np.exp(values - top).sum()))
    return result


def entropy(p: ArrayLike) -> float:
    probs = np.asarray(p, dtype=np.float64)
    mask = probs > 0
    return float(-(probs[mask] * np.log(probs[mask])).sum())


def kl(p: ArrayLike, q: ArrayLike) -> float:
    """KL(p || q); infinite when p puts mass where q has none."""
    pp = np.asarray(p, dtype=np.float64)
    qq = np.asarray(q, dtype=np.float64)
    mask = pp > 0
    if np.any(qq[mask] <= 0):
        return float("inf")
    return float((pp[mask] * (np.log(pp[mask]) - np.log(qq[mask]))).sum())


def risk(q_o: ArrayLike, c: ArrayLike) -> float:
    return kl(q_o, softmax(c))


def pragmatic_value(q_o: ArrayLike, c: ArrayLike) -> float:
    return float(np.dot(np.asarray(q_o, dtype=np.float64), log_softmax(c)))


def ambiguity(q_s: ArrayLike, a: ArrayLike) -> float:
    """``E_q(s)[H(A[:, s])]`` for a column-stochastic likelihood ``A[o, s]``."""
    matrix = np.asarray(a, dtype=np.float64)
    column_entropy = np.array([entropy(matrix[:, s]) for s in range(matrix.shape[1])])
    return float(np.dot(np.asarray(q_s, dtype=np.float64), column_entropy))


def mutual_information(prior: ArrayLike, likelihood: ArrayLike) -> float:
    """``I(type; o) = H(sum_k p_k L_k) - sum_k p_k H(L_k)`` with ``L[k, o]``."""
    p = np.asarray(prior, dtype=np.float64)
    lik = np.asarray(likelihood, dtype=np.float64)
    mixture = p @ lik
    gain = entropy(mixture) - float(sum(p[k] * entropy(lik[k]) for k in range(len(p))))
    return max(gain, 0.0)  # non-negative by Jensen; clamp float rounding below zero


def bayes_update(prior: ArrayLike, likelihood_column: ArrayLike) -> FloatArray:
    """Posterior over a discrete factor given the likelihood of one observation."""
    unnormalised = np.asarray(prior, dtype=np.float64) * np.asarray(
        likelihood_column, dtype=np.float64
    )
    total = unnormalised.sum()
    if total <= 0:
        raise ValueError("observation has zero likelihood under every hypothesis")
    result: FloatArray = unnormalised / total
    return result


def expected_cost(q_o: ArrayLike, c: ArrayLike) -> float:
    """``E_q(o)[-ln softmax(C)]``: the pragmatic cost of a predicted observation."""
    return -pragmatic_value(q_o, c)


@dataclass(frozen=True)
class EFEComponents:
    """One policy's expected free energy, decomposed (spec §12.4, §19).

    ``expected_cost`` is ``E_q(o)[-ln softmax(C)]`` over the preference
    modalities; ``outcome_entropy`` is ``H(q(o))`` of those modalities, so
    ``risk = expected_cost - outcome_entropy`` is the usual KL risk. With
    ``include_state_information`` the state information gain
    ``outcome_entropy - ambiguity`` is part of ``G`` (the full pymdp form);
    without it, ``G = expected_cost - epistemic + future`` (expected cost plus
    parameter information gain), the form the full-board model declares.
    With ``include_parameter_information`` false (the pragmatic-only ablation,
    ModelParameters ``parameter_information_gain: excluded``) the epistemic
    term is still reported but does not enter ``G``. ``epistemic_weight``
    scales the parameter information gain where it enters ``G`` (1 is the
    declared model; E14 sweeps it); the reported ``epistemic`` is unscaled.
    """

    expected_cost: float
    epistemic: float
    outcome_entropy: float = 0.0
    ambiguity: float = 0.0
    future: float = 0.0
    include_state_information: bool = False
    include_parameter_information: bool = True
    epistemic_weight: float = 1.0

    @property
    def risk(self) -> float:
        return self.expected_cost - self.outcome_entropy

    @property
    def state_information(self) -> float:
        return self.outcome_entropy - self.ambiguity

    @property
    def total(self) -> float:
        g = self.expected_cost + self.future
        if self.include_parameter_information:
            g -= self.epistemic_weight * self.epistemic
        if self.include_state_information:
            g -= self.state_information
        return g
