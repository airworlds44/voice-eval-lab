import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from speaker_eval import eligible_flac, select_clips, summarize


def flac_header(seconds, rate=16000):
    packed = (rate << 44) | (seconds * rate)
    return b"fLaC\x80\x00\x00\x22" + bytes(10) + packed.to_bytes(8, "big") + bytes(16)


class SpeakerEvalTests(unittest.TestCase):
    def test_duration_filter_includes_boundaries(self):
        for seconds in (2, 8):
            self.assertTrue(eligible_flac(flac_header(seconds)))
        for seconds in (1, 9):
            self.assertFalse(eligible_flac(flac_header(seconds)))
        self.assertFalse(eligible_flac(b"not flac"))
        self.assertFalse(eligible_flac(flac_header(4, rate=0)))

    def test_selects_earliest_eligible_clip_per_reader_not_archive_order(self):
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / "fixture.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                for file, content in (
                    ("1/8/1-8-0012.flac", flac_header(3)),
                    ("2/3/2-3-0000.flac", flac_header(3)),
                    ("1/8/1-8-0001.flac", flac_header(1)),
                    ("1/8/1-8-0002.flac", flac_header(4)),
                    ("1/8/1-8.trans.txt", b"1-8-0002 FIRST ELIGIBLE\n1-8-0012 LATER"),
                    ("2/3/2-3.trans.txt", b"2-3-0000 OTHER READER\n"),
                ):
                    info = tarfile.TarInfo("LibriSpeech/test-clean/" + file)
                    info.size = len(content)
                    tar.addfile(info, io.BytesIO(content))
            clips = select_clips(archive)
        self.assertEqual([(a, b, c) for a, b, c, _ in clips], [
            ("1", "1-8-0002", "FIRST ELIGIBLE"),
            ("2", "2-3-0000", "OTHER READER"),
        ])

    def test_leave_one_reader_out_keeps_paired_denominator(self):
        one = {"speaker_id": "1", "reference_words": 10,
               "quiet": {"tiny_edits": 3, "base_edits": 1},
               "noise": {"tiny_edits": 5, "base_edits": 1}}
        two = {"speaker_id": "2", "reference_words": 20,
               "quiet": {"tiny_edits": 2, "base_edits": 3},
               "noise": {"tiny_edits": 5, "base_edits": 2}}
        metrics = summarize([one, two])
        self.assertAlmostEqual(metrics["noise"]["base_advantage"], 7 / 30)
        self.assertEqual(metrics["quiet"]["base_advantage_without_one_reader"], [-1 / 20, 2 / 10])
        self.assertEqual(metrics["noise"]["base_advantage_without_one_reader"], [3 / 20, 4 / 10])
        with self.assertRaises(ValueError):
            summarize([one, one])


    def test_published_report_matches_paired_counts_and_model_pins(self):
        root = Path(__file__).resolve().parent
        report = json.loads((root / "speaker-eval-report.json").read_text())
        rows = report["results"]
        self.assertEqual(len(rows), 40)
        self.assertEqual(report["readers"], len(rows))
        self.assertEqual(report["decode_count"], len(rows) * 4)
        self.assertEqual(report["metrics"], summarize(rows))
        for key in ("tiny", "base"):
            pin = json.loads((root / f"{key}.en-report.json").read_text())["metadata"]
            self.assertEqual(report["snapshots"][key]["sha256"], pin["model_sha256"])
        for row in rows:
            self.assertTrue(row["clip_id"].startswith(row["speaker_id"] + "-"))
            self.assertEqual(set(row), {"speaker_id", "clip_id", "reference_words", "quiet", "noise"})
            for label in ("quiet", "noise"):
                self.assertEqual(set(row[label]), {"tiny_edits", "base_edits", "wav_sha256"})


if __name__ == "__main__":
    unittest.main()
