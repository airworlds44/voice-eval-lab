import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from speaker_uncertainty import analyze, paired_bootstrap


def reader(reader_id, words, quiet, noise):
    return {"speaker_id": reader_id, "reference_words": words,
            "quiet": dict(zip(("tiny_edits", "base_edits"), quiet)),
            "noise": dict(zip(("tiny_edits", "base_edits"), noise))}


class SpeakerUncertaintyTests(unittest.TestCase):
    def setUp(self):
        self.rows = [reader("a", 10, (2, 0), (4, 1)), reader("b", 30, (0, 2), (1, 4))]

    def test_draws_keep_model_and_word_counts_paired(self):
        with patch("speaker_uncertainty.random.Random") as random:
            random.return_value.choices.side_effect = lambda cohort, k: [cohort[0], cohort[0]]
            metrics = paired_bootstrap(self.rows, draws=5)
            self.assertEqual(metrics["noise"]["base_advantage"], 0)
            for limit in metrics["noise"]["percentile_interval_95"]:
                self.assertAlmostEqual(limit, 0.3)
            random.return_value.choices.assert_called_with([(10, 2, 3), (30, -2, -3)], k=2)

    def test_pairing_is_order_invariant_and_swapping_models_flips_interval(self):
        original = paired_bootstrap(self.rows, draws=300)
        self.assertEqual(original, paired_bootstrap(self.rows[::-1], draws=300))
        swapped = copy.deepcopy(self.rows)
        for row in swapped:
            for case in ("quiet", "noise"):
                item = row[case]
                item["tiny_edits"], item["base_edits"] = item["base_edits"], item["tiny_edits"]
        for case, result in paired_bootstrap(swapped, draws=300).items():
            lo, hi = original[case]["percentile_interval_95"]
            self.assertAlmostEqual(result["percentile_interval_95"][0], -hi)
            self.assertAlmostEqual(result["percentile_interval_95"][1], -lo)

    def test_invalid_counts_and_repeated_readers_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            paired_bootstrap([self.rows[0]] * 2)
        with self.assertRaisesRegex(ValueError, "word counts"):
            paired_bootstrap([self.rows[0], {**self.rows[1], "reference_words": 0}])

    def test_published_analysis_matches_saved_counts(self):
        root = Path(__file__).resolve().parent
        raw = (root / "speaker-eval-report.json").read_bytes()
        result = analyze(raw)
        self.assertEqual(result, json.loads((root / "speaker-uncertainty-report.json").read_text()))
        for case, metrics in result["metrics"].items():
            self.assertEqual(metrics["base_advantage"], json.loads(raw)["metrics"][case]["base_advantage"])
            lo, hi = metrics["percentile_interval_95"]
            self.assertLess(lo, 0)
            self.assertGreater(hi, 0)
