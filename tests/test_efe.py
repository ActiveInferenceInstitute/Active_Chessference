"""EFE primitives and their decomposition identities (spec §12.4)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from gnn_chess.aif.efe import (
    EFEComponents,
    bayes_update,
    entropy,
    expected_cost,
    kl,
    log_softmax,
    mutual_information,
    risk,
    softmax,
)

probabilities = st.lists(st.floats(0.01, 1.0), min_size=2, max_size=6).map(
    lambda xs: np.array(xs) / sum(xs)
)


@given(probabilities, st.lists(st.floats(-5, 5), min_size=6, max_size=6))
def test_risk_is_expected_cost_minus_entropy(q: np.ndarray, c: list[float]) -> None:
    prefs = np.array(c[: len(q)])
    assert np.isclose(risk(q, prefs), expected_cost(q, prefs) - entropy(q))


@given(probabilities)
def test_kl_is_non_negative_and_zero_on_identity(p: np.ndarray) -> None:
    assert kl(p, p) == pytest.approx(0.0, abs=1e-12)
    assert kl(p, np.full_like(p, 1 / len(p))) >= -1e-12


def test_softmax_and_log_softmax() -> None:
    x = np.array([1.0, 2.0, 3.0])
    assert np.allclose(np.exp(log_softmax(x)), softmax(x))
    assert np.allclose(softmax([0.0, -np.inf]), [1.0, 0.0])


def test_mutual_information_bounds() -> None:
    prior = np.array([0.5, 0.5])
    same = np.array([[0.2, 0.8], [0.2, 0.8]])
    distinct = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert mutual_information(prior, same) == pytest.approx(0.0, abs=1e-12)
    assert mutual_information(prior, distinct) == pytest.approx(np.log(2))


def test_bayes_update() -> None:
    posterior = bayes_update([0.5, 0.5], [0.9, 0.1])
    assert np.allclose(posterior, [0.9, 0.1])
    with pytest.raises(ValueError):
        bayes_update([1.0, 0.0], [0.0, 1.0])


def test_components_total() -> None:
    e = EFEComponents(
        expected_cost=2.0, epistemic=0.5, outcome_entropy=0.3, ambiguity=0.1, future=1.0
    )
    assert e.total == pytest.approx(2.5)
    assert e.risk == pytest.approx(1.7)
    full = EFEComponents(2.0, 0.5, 0.3, 0.1, 1.0, include_state_information=True)
    assert full.total == pytest.approx(2.5 - 0.2)
