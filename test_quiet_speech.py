import struct
import tempfile
import unittest
import wave
from pathlib import Path

from quiet_speech import GAINS_DB, attenuate, summary


class QuietSpeechTests(unittest.TestCase):
    def test_gain_changes_amplitude_not_frame_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = (Path(tmp) / x for x in ("source.wav", "target.wav"))
            with wave.open(str(src), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                f.writeframes(struct.pack("<4h", 1000, -1000, 0, -32768))
            attenuate(src, out, 0)
            self.assertEqual(src.read_bytes(), out.read_bytes())
            attenuate(src, out, -20)
            with wave.open(str(out), "rb") as f:
                self.assertEqual((f.getnframes(), f.getframerate()), (4, 16000))
                self.assertEqual(struct.unpack("<4h", f.readframes(4)), (100, -100, 0, -3277))

    def test_word_error_rate_counts_empty_output_as_deletions(self):
        rows = []
        for gain in GAINS_DB:
            for vad in (False, True):
                rows += [dict(gain_db=gain, vad=vad, reference_words=10,
                              prediction_words=0, edits=10),
                         dict(gain_db=gain, vad=vad, reference_words=20,
                              prediction_words=20, edits=0)]
        groups = summary(rows)
        self.assertEqual(len(groups), 6)
        self.assertTrue(all(g["empty_outputs"] == 1 and g["wer"] == 1 / 3 for g in groups))
