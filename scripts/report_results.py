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


def agreement_bounds(total, counts):
    """Bound the intersection of sets with known sizes and unknown overlap."""
    if total < 1 or len(counts) < 2 or any(c < 0 or c > total for c in counts):
        raise ValueError("Invalid marginal counts")
    return max(0, sum(counts) - (len(counts) - 1) * total), min(counts)


def error_summary(total, exact, counts):
    """Return position errors, failed strings and bounds on multi-error strings."""
    lower, upper = agreement_bounds(total, counts)
    if not lower <= exact <= upper:
        raise ValueError("Exact agreement is inconsistent with the marginals")
    errors = total * len(counts) - sum(counts)
    failed = total - exact
    extra = errors - failed
    # Every string with multiple errors accounts for 1 to (positions - 1) extras.
    return errors, failed, math.ceil(extra / (len(counts) - 1)), min(failed, extra)


def main():
    with (ROOT / "docs/evaluation_counts.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["run"]
            total, correct = int(row["images"]), int(row["exact"])
            digits = [int(row[f"digit_{i}"]) for i in range(1, 5)]
            errors, failed, fewest, most = error_summary(total, correct, digits)
            if name in {"real1500_qa", "final"}:
                print(f"{name}: {correct}/{total} after review (consistency only)")
                continue
            low, high = wilson(correct, total)
            print(f"{name}: {correct}/{total} = {correct / total:.1%}   95% Wilson [{low:.1%}, {high:.1%}]")
            lower, upper = agreement_bounds(total, digits)
            print(f"  Exact matches allowed by marginals: {lower}..{upper}")
            print(f"  {errors} position errors in {failed} strings, multiple errors in {fewest}..{most}")


if __name__ == "__main__":
    main()
