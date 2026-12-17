"""Recompute historical whole-image estimates from aggregate counts only."""

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wilson(correct, total):
    """Two-sided 95% Wilson interval for one Bernoulli trial per image."""
    if total <= 0 or not 0 <= correct <= total:
        raise ValueError("Invalid binomial counts")
    z = 1.959963984540054
    p = correct / total
    center = p + z**2 / (2 * total)
    radius = z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total)
    scale = 1 + z**2 / total
    return max(0, (center - radius) / scale), min(1, (center + radius) / scale)


def main():
    with (ROOT / "docs/evaluation_counts.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["run"]
            total, correct = int(row["images"]), int(row["exact"])
            digits = [int(row[f"digit_{i}"]) for i in range(1, 5)]
            if min(digits) < correct or max(digits) > total or sum(digits) > 3 * total + correct:
                raise ValueError(f"Inconsistent counts for {name}")
            if name in {"real1500_qa", "final"}:
                print(f"{name}: {correct}/{total} after review (consistency only)")
                continue
            low, high = wilson(correct, total)
            print(f"{name}: {correct}/{total} = {correct / total:.1%}   95% Wilson [{low:.1%}, {high:.1%}]")


if __name__ == "__main__":
    main()
