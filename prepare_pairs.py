"""Prepare quiet and 10 dB SNR Gaussian-noise variants of LibriSpeech samples."""
import argparse
import csv
import hashlib
import subprocess
import wave
from pathlib import Path

DATASET_REVISION = "5be91486e11a2d616f4ec5db8d3fd248585ac07a"
SEED = 20261208


def main():
    import numpy as np
    import pyarrow.parquet as pq
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = sorted(pq.read_table(args.parquet, columns=["id", "text", "audio"]).to_pylist(),
                  key=lambda row: row["id"])
    selected = []
    for row in rows:
        command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0",
                   "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]
        pcm = subprocess.run(command, input=row["audio"]["bytes"], capture_output=True, check=True).stdout
        clean = np.frombuffer(pcm, dtype="<i2").astype("float64") / 32768
        if not (32000 <= len(clean) <= 128000) or not clean.any():
            continue
        selected.append((row, clean))
        if len(selected) == 10:
            break
    if len(selected) != 10:
        raise ValueError("need 10 non-silent clips between two and eight seconds")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "condition", "reference", "audio"])
        for row, clean in selected:
            ident = row["id"]
            if not ident or any(c not in "0123456789-" for c in ident):
                raise ValueError("unexpected LibriSpeech clip ID")
            seed = int.from_bytes(hashlib.sha256(f"{SEED}:{ident}".encode()).digest()[:8], "big")
            noise = np.random.default_rng(seed).standard_normal(len(clean))
            rms = lambda x: np.sqrt(np.mean(x * x))
            noisy = clean + noise * (rms(clean) / rms(noise) / np.sqrt(10))
            scale = min(1.0, 0.95 / max(np.max(np.abs(clean)), np.max(np.abs(noisy))))
            for condition, samples in (("quiet", clean), ("noise", noisy)):
                name = f"{ident}-{condition}.wav"
                with wave.open(str(args.output / name), "wb") as out:
                    out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    out.writeframes(np.rint(samples * scale * 32768).astype("<i2").tobytes())
                writer.writerow([ident, condition, row["text"], name])


if __name__ == "__main__":
    main()
