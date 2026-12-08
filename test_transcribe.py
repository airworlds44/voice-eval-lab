import csv
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

from transcribe import load_cases, measure


class RunnerTests(unittest.TestCase):
    def test_consumes_lazy_segments_before_recording_elapsed_time(self):
        events = []

        class Model:
            def transcribe(self, path, **kwargs):
                def segments():
                    events.append(path)
                    yield SimpleNamespace(text=" hello")
                return segments(), None

        def clock():
            return 1.123 if events else 1.0

        self.assertEqual(measure(Model(), "clip.wav", clock), ("hello", 123))

    def test_measure_passes_vad_flag_and_preserves_off_default(self):
        calls = []

        class Model:
            def transcribe(self, path, **kwargs):
                calls.append(kwargs["vad_filter"])
                return [], None

        model = Model()
        measure(model, "clip.wav")
        measure(model, "clip.wav", vad_filter=True)
        self.assertEqual(calls, [False, True])

    def test_loads_pairs_and_rejects_disagreeing_references(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for condition in ("quiet", "noise"):
                with wave.open(str(root / (condition + ".wav")), "wb") as f:
                    f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    f.writeframes(b"\x00\x00" * 16)
            manifest = root / "manifest.csv"
            def write(ref):
                with manifest.open("w", newline="") as f:
                    csv.writer(f).writerows([
                        ("pair_id", "condition", "reference", "audio"),
                        ("a", "quiet", "hello", "quiet.wav"),
                        ("a", "noise", ref, "noise.wav"),
                    ])
            write("hello")
            self.assertEqual([c[0] for c in load_cases(manifest)], ["a:quiet", "a:noise"])
            write("different")
            with self.assertRaises(ValueError):
                load_cases(manifest)


if __name__ == "__main__":
    unittest.main()
