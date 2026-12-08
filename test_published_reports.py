"""Check that published metrics and matched comparisons are internally consistent."""
import json
import unittest
from pathlib import Path

from quiet_speech import GAINS_DB, summary as quiet_summary
from speech_free import DURATIONS, SEEDS, summarize as control_summary

ROOT = Path(__file__).resolve().parent


def report(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


class PublishedReportTests(unittest.TestCase):
    def test_controls_are_paired_and_metrics_recompute(self):
        off = report("speech-free-report.json")
        on = report("speech-free-vad-report.json")
        self.assertFalse(off["vad_filter"])
        self.assertTrue(on["vad_filter"])
        for key in ("noise_dbfs_rms", "sample_rate", "device", "compute_type",
                    "beam_size", "language", "condition_on_previous_text"):
            self.assertEqual(off[key], on[key])
        expected_cases = {
            (condition, seed, seconds)
            for condition in ("silence", "noise")
            for seed, seconds in zip(SEEDS, DURATIONS, strict=True)
        }
        expected_models = {
            report(name + "-report.json")["metadata"]["snapshot"]:
            report(name + "-report.json")["metadata"]["model_sha256"]
            for name in ("tiny.en", "base.en")
        }
        compared_inputs = set()
        for run in (off, on):
            models = {m["snapshot"]: m["model_sha256"] for m in run["models"]}
            self.assertEqual(len(run["models"]), len(expected_models))
            self.assertEqual(models, expected_models)
            for model in run["models"]:
                rows = model["rows"]
                cases = {(r["condition"], r["seed"], r["seconds"]) for r in rows}
                self.assertEqual(len(rows), len(expected_cases))
                self.assertEqual(cases, expected_cases)
                self.assertEqual(control_summary(rows), model["summary"])
                compared_inputs.add(frozenset(
                    (r["condition"], r["seed"], r["seconds"], r["audio_sha256"])
                    for r in rows
                ))
        self.assertEqual(len(compared_inputs), 1, "control WAVs differ across runs")

    def test_quiet_speech_uses_matched_audio_and_recomputes_metrics(self):
        run = report("quiet-speech-report.json")
        baseline = report("base.en-report.json")["metadata"]
        self.assertEqual(run["model_sha256"], baseline["model_sha256"])
        by_key = {(r["case"], r["gain_db"], r["vad"]): r for r in run["rows"]}
        cases = {key for key in baseline["audio_sha256"] if key.endswith(":quiet")}
        expected_keys = {(case, gain, vad) for case in cases
                         for gain in GAINS_DB for vad in (False, True)}
        self.assertEqual(len(run["rows"]), len(expected_keys))
        self.assertEqual(set(by_key), expected_keys)
        for case in cases:
            self.assertEqual(by_key[case, 0, False]["audio_sha256"],
                             baseline["audio_sha256"][case])
            for gain in GAINS_DB:
                off, on = (by_key[case, gain, vad] for vad in (False, True))
                for field in ("audio_sha256", "reference_words"):
                    self.assertEqual(off[field], on[field])
        self.assertEqual(quiet_summary(run["rows"]), run["groups"])
