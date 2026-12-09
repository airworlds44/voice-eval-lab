"""Run a paired Whisper comparison on one LibriSpeech test-clean clip per reader."""
import argparse
import hashlib
import json
import re
import subprocess
import tarfile
import tempfile
import wave
from importlib.metadata import version
from pathlib import Path

from prepare_pairs import SEED
from transcribe import measure
from voice_eval import distance, words

ARCHIVE_MD5 = "32fa31d27d2e1cad72775fee3f4849a9"
MEMBER = re.compile(r"LibriSpeech/test-clean/(\d+)/(\d+)/(\d+-\d+)(?:-(\d+)\.flac|(\.trans\.txt))")
CONDITIONS = ("quiet", "noise")


def eligible_flac(data):
    """Check duration from the FLAC STREAMINFO header without decoding every clip."""
    if len(data) < 42 or data[:4] != b"fLaC" or (data[4] & 127) != 0:
        return False
    if int.from_bytes(data[5:8], "big") != 34:
        return False
    packed = int.from_bytes(data[18:26], "big")
    rate = packed >> 44
    samples = packed & ((1 << 36) - 1)
    return rate > 0 and 2 * rate <= samples <= 8 * rate


def select_clips(archive):
    """Stream matching members only. Return each reader's first eligible clip by ID."""
    selected = {}
    references = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            match = MEMBER.fullmatch(member.name)
            if not member.isfile() or not match:
                continue
            speaker, chapter, prefix, utterance, transcript = match.groups()
            if prefix != f"{speaker}-{chapter}":
                raise ValueError("inconsistent LibriSpeech member name")
            with tar.extractfile(member) as stream:
                if transcript:
                    for line in stream.read().decode("utf-8").splitlines():
                        clip_id, reference = line.split(maxsplit=1)
                        references[clip_id] = reference
                    continue
                clip_id = f"{prefix}-{utterance}"
                if speaker in selected and selected[speaker][0] <= clip_id:
                    continue
                data = stream.read()
                if eligible_flac(data):
                    selected[speaker] = (clip_id, data)
    if not selected or any(clip_id not in references for clip_id, _ in selected.values()):
        raise ValueError("expected a transcript for each selected reader")
    return [(speaker, clip_id, references[clip_id], data)
            for speaker, (clip_id, data) in sorted(selected.items())]


def variant_wavs(clip_id, flac, directory):
    import numpy as np

    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0",
           "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]
    pcm = subprocess.run(cmd, input=flac, capture_output=True, check=True).stdout
    clean = np.frombuffer(pcm, dtype="<i2").astype("float64") / 32768
    if not clean.any() or not 32000 <= len(clean) <= 128000:
        raise ValueError(f"unexpected PCM for {clip_id}")
    seed = int.from_bytes(hashlib.sha256(f"{SEED}:{clip_id}".encode()).digest()[:8], "big")
    noise = np.random.default_rng(seed).standard_normal(len(clean))
    noisy = clean + noise * np.sqrt(np.mean(clean * clean) / np.mean(noise * noise) / 10)
    scale = min(1.0, 0.95 / max(np.max(np.abs(clean)), np.max(np.abs(noisy))))
    for condition, samples in (("quiet", clean), ("noise", noisy)):
        path = directory / f"{condition}.wav"
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            out.writeframes(np.rint(samples * scale * 32768).astype("<i2").tobytes())
        yield condition, path


def summarize(rows):
    if len(rows) < 2 or len({row["speaker_id"] for row in rows}) != len(rows):
        raise ValueError("need at least two independent readers")
    output = {}
    for condition in CONDITIONS:
        n = sum(row["reference_words"] for row in rows)
        if any(row["reference_words"] < 1 for row in rows):
            raise ValueError("reference word counts must be positive")
        tiny = sum(row[condition]["tiny_edits"] for row in rows)
        base = sum(row[condition]["base_edits"] for row in rows)
        # Positive means Base made fewer edits per reference word.
        leave_one_out = [
            (tiny - base - (r[condition]["tiny_edits"] - r[condition]["base_edits"]))
            / (n - r["reference_words"])
            for r in rows
        ]
        output[condition] = {
            "reference_words": n,
            "tiny_word_edits": tiny,
            "base_word_edits": base,
            "tiny_wer": tiny / n,
            "base_wer": base / n,
            "base_advantage": (tiny - base) / n,
            "base_advantage_without_one_reader": [min(leave_one_out), max(leave_one_out)],
        }
    return output


def fingerprint(path, kind="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, kind).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("tiny_snapshot", type=Path)
    p.add_argument("base_snapshot", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    if fingerprint(args.archive, lambda: hashlib.md5(usedforsecurity=False)) != ARCHIVE_MD5:
        p.error("archive does not match the OpenSLR test-clean checksum")
    clips = select_clips(args.archive)
    if len(clips) != 40:
        p.error(f"expected 40 readers, found {len(clips)}")

    from faster_whisper import WhisperModel

    snapshots = {"tiny": args.tiny_snapshot, "base": args.base_snapshot}
    models = {key: WhisperModel(str(path.resolve()), device="cpu", compute_type="int8", cpu_threads=2)
              for key, path in snapshots.items()}
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        for index, (speaker, clip_id, reference, flac) in enumerate(clips):
            ref = words(reference)
            if not ref:
                raise ValueError(f"empty normalized reference for {clip_id}")
            row = {"speaker_id": speaker, "clip_id": clip_id, "reference_words": len(ref)}
            for offset, (condition, wav) in enumerate(variant_wavs(clip_id, flac, Path(directory))):
                scores = {}
                order = ("tiny", "base") if (index + offset) % 2 == 0 else ("base", "tiny")
                for model_key in order:
                    prediction, _ = measure(models[model_key], wav)
                    scores[f"{model_key}_edits"] = distance(ref, words(prediction))
                row[condition] = {**scores, "wav_sha256": fingerprint(wav)}
            rows.append(row)

    report = {
        "archive_sha256": fingerprint(args.archive),
        "archive": "OpenSLR 12 LibriSpeech test-clean",
        "readers": len(rows),
        "decode_count": len(rows) * len(models) * len(CONDITIONS),
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        "package_versions": {name: version(name) for name in ("faster-whisper", "ctranslate2", "numpy", "av")},
        "snapshots": {key: {"name": path.name, "sha256": fingerprint(path / "model.bin")}
                      for key, path in snapshots.items()},
        "settings": {"language": "en", "device": "cpu", "compute_type": "int8", "threads": 2,
                     "beam_size": 1, "condition_on_previous_text": False, "vad_filter": False,
                     "noise": "seeded additive Gaussian", "snr_db": 10, "seed": SEED},
        "metrics": summarize(rows),
        "results": rows,
    }
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
