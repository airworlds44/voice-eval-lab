"""Score transcriptions against reference text. No model or internet required."""
import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict
from statistics import median, quantiles

def words(value):
    return re.findall(r"[^\W_]+(?:['’][^\W_]+)*",
                      unicodedata.normalize("NFKC", value).casefold().replace("’", "'"))

def distance(reference, hypothesis):
    row = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        new = [i]
        for j, actual in enumerate(hypothesis, 1):
            new.append(min(row[j] + 1, new[j-1] + 1, row[j-1] + (actual != expected)))
        row = new
    return row[-1]

def evaluate(rows):
    buckets = defaultdict(list)
    seen = set()
    for row in rows:
        case = row["case_id"].strip()
        condition = row["condition"].strip()
        ref = words(row["reference"])
        if not case or case in seen or not condition or not ref:
            raise ValueError("case IDs must be unique, and condition and reference must be nonempty")
        seen.add(case)
        latency = int(row["latency_ms"])
        if latency < 0:
            raise ValueError("latency_ms cannot be negative")
        result = (distance(ref, words(row["prediction"])), len(ref), latency)
        buckets[("overall", "")].append(result)
        buckets[("condition", condition)].append(result)
    if not seen:
        raise ValueError("CSV contains no cases")
    report = {"conditions": {}}
    for (kind, condition), values in buckets.items():
        edits, tokens, times = zip(*values)
        metrics = {"cases": len(values), "word_edits": sum(edits),
                   "reference_words": sum(tokens), "word_error_rate": sum(edits)/sum(tokens),
                   "median_latency_ms": median(times),
                   "p95_latency_ms": quantiles(times, n=20, method="inclusive")[-1] if len(times) > 1 else None}
        if kind == "overall":
            report[kind] = metrics
        else:
            report["conditions"][condition] = metrics
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    args = parser.parse_args()
    with open(args.csv_path, encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        required = {"case_id", "condition", "reference", "prediction", "latency_ms"}
        if not required.issubset(reader.fieldnames or []):
            parser.error("missing required CSV columns: " + ", ".join(sorted(required)))
        try:
            report = evaluate(reader)
        except (ValueError, AttributeError, TypeError) as exc:
            parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()

