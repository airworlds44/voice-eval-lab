"""Replay paired reader bootstrap intervals from saved Whisper edit counts."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import quantiles

CONDITIONS = ("quiet", "noise")
DRAWS = 20_000
SEED = 20261208


def paired_bootstrap(rows, *, draws=DRAWS, seed=SEED):
    """Sample whole readers, preserving both models and both audio conditions."""
    ordered = sorted(rows, key=lambda row: row["speaker_id"])
    size = len(ordered)
    if size < 2 or len({r["speaker_id"] for r in ordered}) != size:
        raise ValueError("expected at least two distinct readers")
    if draws < 2:
        raise ValueError("expected at least two bootstrap draws")

    cohort = []
    for row in ordered:
        words = row["reference_words"]
        edits = [row[c][f"{m}_edits"] for c in CONDITIONS for m in ("tiny", "base")]
        if type(words) is not int or words <= 0 or any(type(e) is not int or e < 0 for e in edits):
            raise ValueError("expected positive integer word counts and nonnegative integer edit counts")
        cohort.append((words, edits[0] - edits[1], edits[2] - edits[3]))
    point = [sum(v) for v in zip(*cohort)]

    rng = random.Random(seed)
    quiet, noise = [], []
    for _ in range(draws):
        sample = rng.choices(cohort, k=size)
        words, quiet_gap, noisy_gap = map(sum, zip(*sample))
        quiet.append(quiet_gap / words)
        noise.append(noisy_gap / words)

    out = {}
    for condition, gap, values in zip(CONDITIONS, point[1:], (quiet, noise)):
        cuts = quantiles(values, n=40, method="inclusive")
        out[condition] = {
            "base_advantage": gap / point[0],
            "percentile_interval_95": [cuts[0], cuts[-1]],
        }
    return out


def analyze(raw):
    report = json.loads(raw)
    return {
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "readers": len(report["results"]),
        "draws": DRAWS,
        "seed": SEED,
        "resampling_unit": "reader with both models and conditions",
        "weighting": "sum of edit gaps divided by sum of reference words in each draw",
        "interval": "exploratory 95% percentile, linear interpolation",
        "metrics": paired_bootstrap(report["results"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.report.read_bytes()), indent=2, sort_keys=True))
