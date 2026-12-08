import tempfile
import unittest
import wave
from pathlib import Path
from struct import unpack

from speech_free import DURATIONS, RATE, make_controls, summarize


class SpeechFreeTests(unittest.TestCase):
    def test_controls_are_reproducible_paired_and_non_speech(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            first = list(make_controls(Path(a)))
            second = list(make_controls(Path(b)))
            self.assertEqual(len(first), 10)
            for i, (condition, seed, seconds, path) in enumerate(first):
                self.assertEqual(seconds, DURATIONS[i // 2])
                self.assertEqual(first[i][:3], second[i][:3])
                self.assertEqual(path.read_bytes(), second[i][3].read_bytes())
                with wave.open(str(path), "rb") as wav:
                    self.assertEqual(
                        (wav.getframerate(), wav.getnframes(), wav.getsampwidth(), wav.getnchannels()),
                        (RATE, seconds * RATE, 2, 1),
                    )
                    samples = wav.readframes(wav.getnframes())
                if condition == "silence":
                    self.assertFalse(any(samples))
                else:
                    values = unpack(f"<{seconds * RATE}h", samples)
                    rms = (sum(x * x for x in values) / len(values)) ** 0.5
                    self.assertAlmostEqual(rms, 32767 * 10 ** (-30 / 20), delta=1)

    def test_rate_is_time_weighted_and_zero_is_valid(self):
        result = summarize([
            {"condition": "silence", "seconds": 3, "words": 0},
            {"condition": "noise", "seconds": 2, "words": 0},
            {"condition": "noise", "seconds": 6, "words": 4},
        ])
        self.assertEqual(result["silence"]["words_per_minute"], 0)
        self.assertEqual(result["noise"]["fraction_with_words"], 0.5)
        self.assertEqual(result["noise"]["words_per_minute"], 30)
