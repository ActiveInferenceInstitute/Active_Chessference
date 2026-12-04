"""Exact inference over the opponent's legal replies from a noisy board reading.

The rules oracle supplies the finite set of legal replies, so the posterior is
exact: ``P(r | o) ∝ P(r) prod_sq A_sq[o_sq, board_r[sq]]`` with ``P(r)`` the
opponent-type mixture of the M6 reply likelihood. The opponent-type update
marginalises over the reply: ``q(k) ∝ q(k) sum_r L[k, r] P(o | r)``. The naive
baseline decodes each square independently and then picks the legal reply
closest to the decoded board.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gnn_chess.aif.opponent import OpponentTypes
from gnn_chess.encode.features import features
from gnn_chess.oracle.board import Move, Position, legal_moves, push

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ReplyInference:
    replies: tuple[Move, ...]
    likelihood: FloatArray  # L[k, r] under each opponent type
    log_evidence: FloatArray  # ln P(o | r)
    posterior: FloatArray  # P(r | o) under the current type belief
    type_posterior: FloatArray

    def map_reply(self) -> Move:
        return self.replies[int(np.argmax(self.posterior))]


def _log_a(a_sq: FloatArray) -> FloatArray:
    with np.errstate(divide="ignore"):
        out: FloatArray = np.log(a_sq)
    return out


def infer_reply(
    before: Position,
    observation: tuple[int, ...],
    a_sq: FloatArray,
    types: OpponentTypes,
    belief: FloatArray,
) -> ReplyInference:
    """Exact posterior over legal replies and the marginal opponent-type update."""
    replies = tuple(legal_moves(before))
    if not replies:
        raise ValueError("no legal reply to infer")
    boards = [push(before, r).board for r in replies]
    log_a = _log_a(a_sq)
    obs = np.asarray(observation)
    log_evidence = np.array([log_a[obs, np.asarray(b)].sum() for b in boards])
    feats = np.stack([features(push(before, r)) for r in replies])
    lik = types.likelihood(feats, before.turn)
    prior = belief @ lik
    finite = np.isfinite(log_evidence)
    if not finite.any():
        raise ValueError("observation impossible under every legal reply")
    shift = log_evidence[finite].max()
    evidence = np.where(finite, np.exp(log_evidence - shift), 0.0)
    joint = prior * evidence
    posterior = joint / joint.sum()
    type_weights = belief * (lik @ evidence)
    return ReplyInference(replies, lik, log_evidence, posterior, type_weights / type_weights.sum())


def naive_decode(
    before: Position, observation: tuple[int, ...], a_sq: FloatArray
) -> tuple[Move, bool]:
    """Per-square maximum-likelihood decoding, then the nearest legal reply.

    Returns the chosen reply and whether the decoded board was itself a legal
    successor (an exact match).
    """
    decoded = np.argmax(a_sq[np.asarray(observation), :], axis=1)
    best: tuple[int, Move] | None = None
    for reply in legal_moves(before):
        board = np.asarray(push(before, reply).board)
        distance = int((board != decoded).sum())
        if distance == 0:
            return reply, True
        if best is None or distance < best[0]:
            best = (distance, reply)
    assert best is not None
    return best[1], False
