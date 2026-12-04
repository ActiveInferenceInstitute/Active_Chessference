"""Analyze stored Chessference E16 draws and E17 games without playing new games."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("output/results.json")
ELO_DRAWS = Path("output/tournament/interaction_bootstrap.json")
PROBING_GAMES = Path("output/tournament/probing_games.jsonl")
OUTPUT = Path("output/archived_analysis.json")
CONFIDENCE = 0.95
CHECKPOINT = 10
REFERENCE_WEIGHT = 0.0
PROBING_WEIGHT = 16.0
TYPE_INDEX = {"materialist": 1, "positional": 2, "tactician": 3}


def e16_intervals(result: dict[str, Any], elo_draws: dict[str, list[float]]) -> dict[str, Any]:
    """Reuse aligned draws across all published E16 interaction contrasts."""
    replicates = result["protocol"]["bootstrap_samples"]
    if replicates < 2 or {len(series) for series in elo_draws.values()} != {replicates}:
        raise ValueError("The archived Elo draws must share the declared replicate count")

    rows = []
    maxima = [0.0] * replicates
    for factor in result["factors"].values():
        rated_as = {(cell["depth"], cell["setting"]): cell["rated_as"] for cell in factor["cells"]}
        for term in factor["interactions"]:
            shallow, deep = term["shallow"], term["deep"]
            low, high = term["low"], term["high"]
            terms = ((deep, high), (deep, low), (shallow, high), (shallow, low))
            players = [rated_as[cell] for cell in terms]
            draws = [
                (deep_high - deep_low) - (shallow_high - shallow_low)
                for deep_high, deep_low, shallow_high, shallow_low in zip(
                    *(elo_draws[player] for player in players), strict=True
                )
            ]
            if not all(math.isfinite(draw) for draw in draws):
                raise ValueError(f"Nonfinite archived interaction draw for {term['key']}")
            # The four Elo inputs are rounded to hundredths and the stored bounds to tenths.
            quantiles = statistics.quantiles(draws, n=40, method="inclusive")
            if not all(
                math.isclose(bound, archived, abs_tol=0.08)
                for bound, archived in zip(
                    (quantiles[0], quantiles[-1]), term["interval"], strict=True
                )
            ):
                raise ValueError(
                    f"Archived interaction draws disagree with bounds for {term['key']}"
                )
            estimate = term["estimate"]
            se = statistics.stdev(draws)
            if se == 0:
                if not math.isclose(draws[0], estimate, abs_tol=0.1):
                    raise ValueError(f"Zero-variation draw differs from estimate for {term['key']}")
            else:
                maxima = [
                    max(previous, abs(draw - estimate) / se)
                    for previous, draw in zip(maxima, draws, strict=True)
                ]
            rows.append(
                {
                    "key": term["key"],
                    "axis": factor["axis"],
                    "symbol": factor["symbol"],
                    "setting_low": low,
                    "setting_high": high,
                    "depth_from": shallow,
                    "depth_to": deep,
                    "adjacent": term["adjacent"],
                    "rated_players": players,
                    "estimate": estimate,
                    "pointwise_interval": term["interval"],
                    "bootstrap_se": se,
                }
            )

    if len(rows) != 10:
        raise ValueError("Expected all ten published interaction contrasts")
    critical = statistics.quantiles(maxima, n=100, method="inclusive")[94]
    for row in rows:
        radius = row["bootstrap_se"] * critical
        row["simultaneous_interval"] = [
            round(row["estimate"] + direction * radius, 4) for direction in (-1, 1)
        ]

    return {
        "method": "maximum absolute standardized deviation from the published estimate",
        "resampling": "aligned existing bootstrap replicates of the pooled internal Elo fit",
        "scope": "exploratory simultaneous intervals over all ten published E16 interactions",
        "confidence": CONFIDENCE,
        "replicates": replicates,
        "joint_games": result["protocol"]["joint_games"],
        "critical_value": critical,
        "contrasts": rows,
    }


@dataclass(frozen=True)
class GameMeasure:
    brier: float
    log_loss: float
    score: float
    reached_checkpoint: bool


def _game_measure(game: dict[str, Any]) -> GameMeasure:
    probe = game["probe"]
    truth = TYPE_INDEX[probe["truth"]]
    posterior_history = probe["posteriors"]
    log_history = probe["log_truth"]
    if len(posterior_history) != len(log_history) or probe["agent"] not in ("white", "black"):
        raise ValueError("Unexpected E17 observation history or side")
    observed = min(CHECKPOINT, len(posterior_history))
    posterior = posterior_history[observed - 1] if observed else (0.25,) * 4
    log_truth = log_history[observed - 1] if observed else probe["log_prior"]
    if (
        len(posterior) != 4
        or not all(0 <= probability <= 1 for probability in posterior)
        or not math.isclose(math.fsum(posterior), 1.0, abs_tol=2.1e-5)
        or not math.isfinite(log_truth)
        or log_truth > 0
        or not math.isclose(posterior[truth], math.exp(log_truth), abs_tol=1.1e-5)
        or game["white_score"] not in (0.0, 0.5, 1.0)
    ):
        raise ValueError("Invalid E17 checkpoint posterior, log probability or game score")
    brier = math.fsum(
        (probability - (index == truth)) ** 2 for index, probability in enumerate(posterior)
    )
    score = game["white_score"] if probe["agent"] == "white" else 1.0 - game["white_score"]
    return GameMeasure(brier, -log_truth, score, observed == CHECKPOINT)


def e17_diagnostics(protocol: dict[str, Any], games: list[dict[str, Any]]) -> dict[str, Any]:
    """Pair games by recorded experimental unit before differencing weight arms."""
    cells: dict[tuple[float, float], dict[tuple[str, int, str, int], GameMeasure]] = defaultdict(
        dict
    )
    for game in games:
        probe = game["probe"]
        if game["ply_cap"] != protocol["ply_cap"]:
            raise ValueError("Unexpected game cap in archived E17 cohort")
        cell = cells[probe["shrinkage"], probe["weight"]]
        identity = probe["truth"], game["opening"], probe["agent"], game["seed"]
        if identity in cell:
            raise ValueError(f"Duplicate E17 paired unit {identity}")
        cell[identity] = _game_measure(game)

    if len(games) != protocol["games"] or len({game["index"] for game in games}) != len(games):
        raise ValueError("Unexpected E17 game inventory")
    expected_cells = {(s, w) for s in protocol["shrinkages"] for w in protocol["weights"]}
    if set(cells) != expected_cells or CHECKPOINT not in protocol["checkpoints"]:
        raise ValueError("Unexpected E17 design cells or checkpoint")

    rows = []
    for shrinkage in protocol["shrinkages"]:
        reference = cells[shrinkage, REFERENCE_WEIGHT]
        treated = cells[shrinkage, PROBING_WEIGHT]
        if len(reference) != protocol["games_per_cell"] or any(
            set(cells[shrinkage, weight]) != set(reference) for weight in protocol["weights"]
        ):
            raise ValueError(f"Incomplete E17 paired units at shrinkage {shrinkage}")
        identities = sorted(reference)
        test = [treated[key] for key in identities]
        base = [reference[key] for key in identities]
        score_deltas = [a.score - b.score for a, b in zip(test, base, strict=True)]
        rows.append(
            {
                "shrinkage": shrinkage,
                "pairs": len(identities),
                "reached_ten_reference": sum(row.reached_checkpoint for row in base),
                "reached_ten_weight": sum(row.reached_checkpoint for row in test),
                "paired_brier_delta": statistics.mean(
                    a.brier - b.brier for a, b in zip(test, base, strict=True)
                ),
                "paired_log_loss_delta": statistics.mean(
                    a.log_loss - b.log_loss for a, b in zip(test, base, strict=True)
                ),
                "paired_score_delta": statistics.mean(score_deltas),
                "score_changes": {
                    "lower": sum(delta < 0 for delta in score_deltas),
                    "equal": score_deltas.count(0),
                    "higher": sum(delta > 0 for delta in score_deltas),
                },
            }
        )

    return {
        "scope": "descriptive paired contrasts on the retained synthetic opponent mixture",
        "checkpoint_opponent_replies": CHECKPOINT,
        "early_finish": "last recorded posterior carried forward, or the prior if no reply",
        "brier": "sum of squared errors over the four hypothetical classes, lower is better",
        "log_loss": "negative retained log probability of the true type, in nats, lower is better",
        "measure_precision": "uses the archived posterior probabilities and log probabilities",
        "truth_classes": protocol["true_types"],
        "posterior_classes": ["uniform", *TYPE_INDEX],
        "pairing": ["shrinkage", "true type", "opening", "agent colour", "seed"],
        "weight": PROBING_WEIGHT,
        "reference_weight": REFERENCE_WEIGHT,
        "total_games": len(games),
        "agent_wins": sum(game.score == 1.0 for cell in cells.values() for game in cell.values()),
        "cells": rows,
    }


def build_receipt(root: Path) -> dict[str, Any]:
    inputs = {path: (root / path).read_bytes() for path in (RESULTS, ELO_DRAWS, PROBING_GAMES)}
    experiments = json.loads(inputs[RESULTS])["experiments"]
    return {
        "schema": "aii.chessference.archived-analysis.v1",
        "command": "python scripts/archived_analysis.py",
        "inputs": {
            path.as_posix(): sha256(content).hexdigest() for path, content in inputs.items()
        },
        "e16": e16_intervals(experiments["E16"]["result"], json.loads(inputs[ELO_DRAWS])),
        "e17": e17_diagnostics(
            experiments["E17"]["result"]["protocol"],
            [json.loads(line) for line in inputs[PROBING_GAMES].splitlines()],
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Require the stored receipt to match.")
    args = parser.parse_args()
    payload = json.dumps(build_receipt(ROOT), indent=2, allow_nan=False) + "\n"
    output = ROOT / OUTPUT
    if args.check:
        if output.read_text(encoding="utf-8") != payload:
            parser.exit(1, f"Archived analysis receipt differs: {OUTPUT}\n")
    else:
        output.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
