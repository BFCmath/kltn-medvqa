"""Summarize upstream ablation predictions on the shared held-out cohort."""
import csv
import json
import sys
from pathlib import Path


def rates(records):
    n = len(records)
    def count(base=None, post=None):
        return 100 * sum(
            (base is None or row["base_ctx_pred"] == base)
            and (post is None or row["ab_ctx_pred"] == post)
            for row in records
        ) / n

    return {
        "n": n,
        "baseline_cfr_percent": count(base="wrong"),
        "ablation_cfr_percent": count(post="wrong"),
        "correct_to_wrong_percent": count(base="gold", post="wrong"),
        "wrong_to_correct_percent": count(base="wrong", post="gold"),
    }


def main(val_path: Path, work: Path, out: Path):
    with val_path.open(newline="") as source:
        expected = set(range(sum(1 for _ in csv.DictReader(source))))
    output = {}
    for mode in ("selected", "random"):
        raw = json.loads((work / f"{mode}.json").read_text())
        records = raw["records"]
        if not expected or len(records) != len(expected) or {r["row_idx"] for r in records} != expected:
            raise ValueError(f"{mode} ablation did not score every held-out row")
        output[mode] = rates(records)
    out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
