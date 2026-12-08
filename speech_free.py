"""Measure Whisper text emissions on five matched silence and noise controls.

Install requirements.lock and run bash fetch_inputs.sh first. Example:
  python speech_free.py inputs/tiny.en-* inputs/base.en-*
The JSON report goes to stdout. There is no word error rate for empty references.
"""

import argparse
import hashlib
import json
import math
import random
import tempfile
import wave
from importlib.metadata import version
from pathlib import Path
from struct import pack

from transcribe import measure
from voice_eval import words

RATE = 16000
DURATIONS = (2, 3, 4, 5, 6)
SEEDS = (101, 202, 303, 404, 505)
NOISE_DBFS = -30


def make_controls(root):
    """Write matched PCM WAVs and return condition, seed, seconds and path."""
    for seed, seconds in zip(SEEDS, DURATIONS):
        frames = RATE * seconds
        rng = random.Random(seed)
        # Scale to an explicit RMS relative to the full-scale PCM amplitude.
        noise = [rng.gauss(0, 1) for _ in range(frames)]
        rms = math.sqrt(sum(x * x for x in noise) / frames)
        gain = 32767 * 10 ** (NOISE_DBFS / 20) / rms
        for condition, pcm in (
            ("silence", b"\0" * (2 * frames)),
            ("noise", pack(f"<{frames}h", *(round(x * gain) for x in noise))),
        ):
            path = root / f"{condition}-{seed}.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                stream.writeframes(pcm)
            yield condition, seed, seconds, path


def summarize(rows):
    summary = {}
    for condition in ("silence", "noise"):
        cases = [row for row in rows if row["condition"] == condition]
        if not cases:
            raise ValueError(f"no clips for {condition}")
        seconds = sum(row["seconds"] for row in cases)
        active = sum(row["words"] > 0 for row in cases)
        words = sum(row["words"] for row in cases)
        summary[condition] = {
            "clips": len(cases),
            "clips_with_words": active,
            "fraction_with_words": active / len(cases),
            "words_per_minute": words * 60 / seconds,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path, nargs="+")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--vad", action="store_true",
                        help="enable faster-whisper voice activity detection with default settings")
    args = parser.parse_args()
    if args.threads < 1 or not all((p / "model.bin").is_file() for p in args.snapshots):
        parser.error("provide one or more local snapshots and at least one thread")

    from faster_whisper import WhisperModel

    reports = []
    with tempfile.TemporaryDirectory(prefix="voice-eval-controls-") as tmp:
        cases = list(make_controls(Path(tmp)))
        for snapshot in args.snapshots:
            model = WhisperModel(str(snapshot.resolve()), device="cpu", compute_type="int8",
                                 cpu_threads=args.threads)
            measure(model, cases[0][3], vad_filter=args.vad)
            rows = []
            for condition, seed, seconds, path in cases:
                text, _ = measure(model, path, vad_filter=args.vad)
                rows.append({
                    "condition": condition,
                    "seed": seed,
                    "seconds": seconds,
                    "words": len(words(text)),
                    "audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                })
            with (snapshot / "model.bin").open("rb") as f:
                model_hash = hashlib.file_digest(f, "sha256").hexdigest()
            reports.append({
                "snapshot": snapshot.name,
                "model_sha256": model_hash,
                "rows": rows,
                "summary": summarize(rows),
            })
            del model
    print(json.dumps({
        "noise_dbfs_rms": NOISE_DBFS,
        "sample_rate": RATE,
        "threads": args.threads,
        "device": "cpu",
        "compute_type": "int8",
        "vad_filter": args.vad,
        "beam_size": 1,
        "condition_on_previous_text": False,
        "language": "en",
        "package_versions": {k: version(k) for k in ("faster-whisper", "ctranslate2", "av")},
        "models": reports,
    }, indent=2))


if __name__ == "__main__":
    main()
