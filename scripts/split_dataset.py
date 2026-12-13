#!/usr/bin/env python3
"""Build deterministic train/val/test CSVs.

    python scripts/split_dataset.py
    python scripts/split_dataset.py --real-labels data/labels.csv --synthetic-labels data/synthetic/labels.csv

Policy:
  * real samples are split into train/val/test; the real test split is the ONLY authoritative metric;
  * synthetic samples fill train/val only (never the real test), so real holdout stays honest;
  * if no real labels exist yet, a synthetic test split is created and clearly marked.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import random


def read_rows(path: pathlib.Path, source: str, image_prefix: str | None = None) -> list[dict]:
    if not path.exists():
        print(f"  (skip missing {path})")
        return []
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            image = (row.get("path") or row.get("image") or "").strip()
            label = (row.get("label") or "").strip()
            if not image or len(label) != 4 or not label.isdigit():
                continue
            if image_prefix:
                image = str(pathlib.Path(image_prefix) / image)
            rows.append({"path": image, "label": label, "source": source})
    print(f"  {source}: {len(rows)} labelled samples from {path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-labels", default="data/labels.csv")
    parser.add_argument("--synthetic-labels", default="data/synthetic/labels.csv")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--real-test-fraction", type=float, default=0.15)
    parser.add_argument("--real-val-fraction", type=float, default=0.15)
    args = parser.parse_args()

    random.seed(args.seed)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    real = read_rows(pathlib.Path(args.real_labels), "real", image_prefix="data/raw_real")
    synthetic = read_rows(pathlib.Path(args.synthetic_labels), "synthetic")

    random.shuffle(real)
    real_count = len(real)
    real_test = max(1, round(real_count * args.real_test_fraction)) if real_count >= 3 else 0
    real_val = max(1, round(real_count * args.real_val_fraction)) if real_count - real_test >= 3 else 0
    real_test_rows = real[:real_test]
    real_val_rows = real[real_test:real_test + real_val]
    real_train_rows = real[real_test + real_val:]

    random.shuffle(synthetic)
    synthetic_test: list[dict] = []
    if not real_test_rows:
        synthetic_test_count = max(1, round(len(synthetic) * 0.05)) if synthetic else 0
        synthetic_test = synthetic[:synthetic_test_count]
        synthetic = synthetic[synthetic_test_count:]
    synthetic_val_count = max(1, round(len(synthetic) * 0.05)) if synthetic else 0
    synthetic_val = synthetic[:synthetic_val_count]
    synthetic_train = synthetic[synthetic_val_count:]

    train_rows = real_train_rows + synthetic_train
    val_rows = real_val_rows + synthetic_val
    test_rows = real_test_rows + synthetic_test
    random.shuffle(train_rows)

    for name, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        path = out / f"{name}.csv"
        write_rows(path, rows)
        real_n = sum(1 for row in rows if row["source"] == "real")
        syn_n = len(rows) - real_n
        print(f"  {name}: {len(rows)} rows (real={real_n}, synthetic={syn_n}) -> {path}")

    for name, rows in (
        ("real_train", real_train_rows),
        ("real_val", real_val_rows),
        ("real_test", real_test_rows),
        ("synthetic_train", synthetic_train),
        ("synthetic_val", synthetic_val),
    ):
        write_rows(out / f"{name}.csv", rows)

    if not real_test_rows:
        print("  ! no real labels yet: TEST is synthetic. Add real labels before quoting accuracy.")
    else:
        print(f"  real test holdout: {len(real_test_rows)} images (never used for training)")


def write_rows(path: pathlib.Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label", "source"])
        writer.writerows([[row["path"], row["label"], row["source"]] for row in rows])


if __name__ == "__main__":
    main()
