"""Transcribe a paired WAV manifest with a pinned faster-whisper model snapshot."""
import argparse
import csv
import hashlib
import json
import platform
import time
import wave
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path


FIELDS = ["case_id", "condition", "reference", "prediction", "latency_ms"]


def load_cases(manifest):
    manifest = Path(manifest).resolve()
    with manifest.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    pairs = defaultdict(dict)
    for row in rows:
        pair = row["pair_id"].strip()
        condition = row["condition"].strip()
        ref = row["reference"].strip()
        root = manifest.parent
        wav = (root / row["audio"]).resolve()
        if wav != root and root not in wav.parents:
            raise ValueError("audio paths must stay within the manifest directory")
        if not pair or not ref or condition not in {"quiet", "noise"} or condition in pairs[pair]:
            raise ValueError("expected one quiet and one noise WAV per pair")
        with wave.open(str(wav), "rb") as f:
            if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 16000):
                raise ValueError("expected 16 kHz mono PCM16 WAV")
            frames = f.getnframes()
        pairs[pair][condition] = (ref, wav, frames)
    if not pairs:
        raise ValueError("manifest is empty")
    cases = []
    for pair, variants in sorted(pairs.items()):
        if set(variants) != {"quiet", "noise"} or variants["quiet"][::2] != variants["noise"][::2]:
            raise ValueError(f"mismatched reference or duration for pair: {pair}")
        for condition in ("quiet", "noise"):
            ref, wav, _ = variants[condition]
            cases.append((f"{pair}:{condition}", condition, ref, wav))
    return cases


def measure(model, audio, clock=time.perf_counter, *, vad_filter=False):
    start = clock()
    segments, _ = model.transcribe(str(audio), language="en", beam_size=1,
                                    vad_filter=vad_filter, condition_on_previous_text=False)
    text = "".join(segment.text for segment in segments).strip()
    return text, round((clock() - start) * 1000)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    from faster_whisper import WhisperModel
    from voice_eval import evaluate

    cases = load_cases(args.manifest)
    snapshot = args.snapshot.resolve()
    if not snapshot.is_dir() or args.threads < 1:
        p.error("provide a local model snapshot and at least one thread")
    model = WhisperModel(str(snapshot), device="cpu", compute_type="int8", cpu_threads=args.threads)
    measure(model, cases[0][3])  # Exclude initialization and one warm-up decode.
    rows = []
    for case, condition, ref, audio in cases:
        text, latency = measure(model, audio)
        rows.append(dict(case_id=case, condition=condition, reference=ref,
                         prediction=text, latency_ms=latency))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with (snapshot / "model.bin").open("rb") as model_file:
        fingerprint = hashlib.file_digest(model_file, "sha256").hexdigest()
    metadata = {
        "snapshot": snapshot.name,
        "model_sha256": fingerprint,
        "package_versions": {k: version(k) for k in ("faster-whisper", "ctranslate2", "av", "numpy")},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "threads": args.threads,
        "settings": {"device": "cpu", "compute_type": "int8", "language": "en", "beam_size": 1,
                     "vad_filter": False, "condition_on_previous_text": False},
        "audio_sha256": {case: hashlib.sha256(path.read_bytes()).hexdigest() for case, _, _, path in cases},
        "latency_boundary": "WAV path submission through fully consuming segments; excludes model load and warm-up.",
    }
    (args.output / "report.json").write_text(json.dumps({
        "metadata": metadata, "metrics": evaluate(rows)}, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
