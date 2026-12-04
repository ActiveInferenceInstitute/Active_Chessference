"""Checks for the Chessference archival analysis receipt."""

import json
import math
import unittest

from scripts.archived_analysis import OUTPUT, ROOT, _game_measure, build_receipt


class ArchivedAnalysisTests(unittest.TestCase):
    def test_early_finish_carries_last_posterior_without_counting_reach(self) -> None:
        game = {
            "white_score": 0.0,
            "probe": {
                "agent": "black",
                "truth": "materialist",
                "posteriors": [[0.1, 0.6, 0.2, 0.1]],
                "log_truth": [math.log(0.6)],
                "log_prior": math.log(0.25),
            },
        }

        measure = _game_measure(game)

        self.assertFalse(measure.reached_checkpoint)
        self.assertAlmostEqual(measure.brier, 0.22)
        self.assertAlmostEqual(measure.log_loss, -math.log(0.6))
        self.assertEqual(measure.score, 1)

    def test_aligned_archived_draws_and_paired_games(self) -> None:
        receipt = build_receipt(ROOT)
        self.assertEqual(
            (ROOT / OUTPUT).read_text(encoding="utf-8"),
            json.dumps(receipt, indent=2, allow_nan=False) + "\n",
        )
        e16 = receipt["e16"]
        e17 = receipt["e17"]
        self.assertEqual(e16["joint_games"], 1984)
        self.assertEqual(e16["replicates"], 1000)
        self.assertEqual(len(e16["contrasts"]), 10)
        gamma = next(row for row in e16["contrasts"] if row["symbol"] == "γ")
        self.assertEqual(gamma["pointwise_interval"], [-272.1, 58.6])
        self.assertEqual(gamma["simultaneous_interval"], [-343.0445, 128.4445])
        epistemic = e16["contrasts"][0]
        self.assertEqual(epistemic["rated_players"][2:], ["gnn-h1", "gnn-h1"])
        self.assertEqual(e17["total_games"], 1536)
        self.assertEqual(e17["agent_wins"], 1533)
        declared, _, blurred, _ = e17["cells"]
        self.assertEqual(declared["pairs"], 96)
        self.assertEqual(declared["score_changes"], {"lower": 1, "equal": 94, "higher": 1})
        self.assertEqual(declared["paired_score_delta"], 0)
        self.assertEqual(declared["reached_ten_reference"], 86)
        self.assertEqual(declared["reached_ten_weight"], 88)
        self.assertAlmostEqual(declared["paired_brier_delta"], -0.08219, places=5)
        self.assertAlmostEqual(blurred["paired_brier_delta"], 0.05374, places=5)
