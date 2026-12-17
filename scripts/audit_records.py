"""Audit partition overlap and recover aggregate study records, without inference."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVALUATIONS = {
    "pretrain": "eval_pretrain",
    "finetune": "eval_finetune",
    "realonly": "eval",
    "real1500": "eval1500",
    "real1500_qa": "eval1500_qa",
    "final": "eval_final",
}
SPLITS = ("train", "val", "test")


def audit_splits(root):
    """Report duplicate counts only. No filenames, labels or hashes leave this function."""
    root = root.resolve()
    content, paths = {}, {}
    for split in SPLITS:
        manifest = root / "data" / "processed" / f"real_{split}.csv"
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            files = [(root / row["path"]).resolve() for row in csv.DictReader(stream)]
        if not files or any(not path.is_relative_to(root / "data") or not path.is_file() for path in files):
            raise ValueError(f"Empty partition or missing/out-of-scope sample in {split}")
        paths[split] = Counter(files)
        content[split] = Counter(hashlib.sha256(path.read_bytes()).digest() for path in files)

    return {
        "comparison": "SHA-256 of original file bytes",
        "partitions": {
            name: {
                "images": content[name].total(),
                "unique_paths": len(paths[name]),
                "unique_files_by_content": len(content[name]),
            }
            for name in SPLITS
        },
        "shared": {
            f"{a}_{b}": {
                "paths": len(paths[a].keys() & paths[b].keys()),
                "file_digests": len(content[a].keys() & content[b].keys()),
            }
            for a, b in combinations(SPLITS, 2)
        },
    }


def count(rate, n):
    if not 0 <= rate <= 1 or n <= 0 or not math.isclose(rate * n, round(rate * n), abs_tol=1e-4):
        raise ValueError("Incompatible rate and sample count")
    return round(rate * n)


def recover_records(root):
    """Cross-check all evaluations and export the two original learning curves."""
    with (root / "docs/evaluation_counts.csv").open(encoding="utf-8", newline="") as stream:
        expected = {r["run"]: r for r in csv.DictReader(stream)}
    if set(expected) != set(EVALUATIONS):
        raise ValueError("Unexpected runs in the public record")
    for name, stem in EVALUATIONS.items():
        data = json.loads((root / f"runs/{stem}.json").read_text(encoding="utf-8"))
        n = data["count"]
        actual = [n, count(data["sequence_accuracy"], n)]
        actual.extend(count(rate, n) for rate in data["per_digit_accuracy"])
        fields = ["images", "exact", "digit_1", "digit_2", "digit_3", "digit_4"]
        if actual != [int(expected[name][k]) for k in fields]:
            raise ValueError(f"Aggregate counts changed in {name}")
    records = []
    for name in ("realonly", "real1500"):
        data = json.loads((root / f"runs/{name}/metrics.json").read_text(encoding="utf-8"))
        n = data["val_samples"]
        history = data["history"]
        if [r["epoch"] for r in history] != list(range(1, data["epochs"] + 1)):
            raise ValueError(f"Missing or repeated epoch in {name}")
        for row in history:
            records.append({
                "run": name,
                "epoch": row["epoch"],
                "training_loss": round(row["train_loss"], 6),
                "validation_exact": count(row["val_sequence_accuracy"], n),
                "validation_size": n,
            })
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for aggregate files")
    destination = parser.parse_args().output
    summary = audit_splits(ROOT)
    records = recover_records(ROOT)
    destination.mkdir(exist_ok=False, parents=True)
    (destination / "partition_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (destination / "learning_curves.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(f"Checked {len(EVALUATIONS)} evaluations and {len(records)} epochs.")
    print(json.dumps(summary, indent=2))
