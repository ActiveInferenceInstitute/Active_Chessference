"""Calibration of categorical posteriors (SPEC §17.3): ECE, Brier, log loss, bins."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class ReliabilityBin:
    low: float
    high: float
    count: int
    confidence: float
    accuracy: float


@dataclass(frozen=True)
class CalibrationReport:
    n: int
    ece: float
    brier: float
    log_loss: float
    accuracy: float
    bins: tuple[ReliabilityBin, ...]

    def to_json(self) -> dict[str, object]:
        return {
            "n": self.n,
            "ece": round(self.ece, 4),
            "brier": round(self.brier, 4),
            "log_loss": round(self.log_loss, 4),
            "accuracy": round(self.accuracy, 4),
            "bins": [
                {
                    "low": b.low,
                    "high": b.high,
                    "count": b.count,
                    "confidence": round(b.confidence, 4),
                    "accuracy": round(b.accuracy, 4),
                }
                for b in self.bins
            ],
        }


def calibration(
    probabilities: ArrayLike, labels: ArrayLike, *, bins: int = 10
) -> CalibrationReport:
    """Top-label ECE with equal-width bins, multi-class Brier score and log loss."""
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2 or y.shape != (p.shape[0],) or p.shape[0] == 0:
        raise ValueError("probabilities must be [n, k] and labels [n]")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("each probability row must sum to one")
    n, k = p.shape
    confidence = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.searchsorted(edges, confidence, side="right") - 1, 0, bins - 1)
    table = []
    ece = 0.0
    for b in range(bins):
        mask = which == b
        count = int(mask.sum())
        conf = float(confidence[mask].mean()) if count else 0.0
        acc = float(correct[mask].mean()) if count else 0.0
        ece += count / n * abs(conf - acc)
        table.append(ReliabilityBin(float(edges[b]), float(edges[b + 1]), count, conf, acc))
    onehot = np.eye(k)[y]
    brier = float(((p - onehot) ** 2).sum(axis=1).mean())
    log_loss = float(-np.log(np.clip(p[np.arange(n), y], 1e-12, 1.0)).mean())
    return CalibrationReport(n, float(ece), brier, log_loss, float(correct.mean()), tuple(table))
