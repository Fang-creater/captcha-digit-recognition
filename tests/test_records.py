"""Tests for the public aggregate data and the private-record audit on toy inputs."""

import csv
import json
import math
from pathlib import Path

import pytest

from scripts.audit_records import audit_splits, count

ROOT = Path(__file__).resolve().parents[1]


def test_duplicate_detection_and_privacy(tmp_path):
    data = tmp_path / "data"
    manifests = data / "processed"
    manifests.mkdir(parents=True)
    for filename, content in {"a": b"same", "b": b"other", "c": b"same"}.items():
        (data / filename).write_bytes(content)
    for partition, name in [("train", "a"), ("val", "b"), ("test", "c")]:
        (manifests / f"real_{partition}.csv").write_text(f"path,label\ndata/{name},private\n")
    report = audit_splits(tmp_path)
    assert report["shared"]["train_test"] == {"paths": 0, "file_digests": 1}
    assert report["shared"]["train_val"] == {"paths": 0, "file_digests": 0}
    assert "private" not in json.dumps(report)
    assert "data/" not in json.dumps(report)


def test_reject_paths_outside_dataset(tmp_path):
    manifests = tmp_path / "data" / "processed"
    manifests.mkdir(parents=True)
    (tmp_path / "external").write_bytes(b"test")
    (manifests / "real_train.csv").write_text("path\nexternal\n")
    with pytest.raises(ValueError, match="out-of-scope"):
        audit_splits(tmp_path)


def test_rate_conversion():
    assert count(0.9777777791023254, 225) == 220
    for value in (0.5, -1, 1.2, float("nan")):
        with pytest.raises(ValueError):
            count(value, 225)


def test_partition_record():
    record = json.loads((ROOT / "docs/records/partition_audit.json").read_text())
    for split, n in [("train", 1050), ("val", 225), ("test", 225)]:
        assert record["partitions"][split] == {
            "images": n, "unique_paths": n, "unique_files_by_content": n,
        }
    assert set(record["shared"]) == {"train_val", "train_test", "val_test"}
    assert all(pair == {"paths": 0, "file_digests": 0} for pair in record["shared"].values())


@pytest.mark.parametrize("name,epochs,n,first,best", [
    ("realonly", 80, 45, 65, 31),
    ("real1500", 60, 225, 35, 222),
])
def test_archived_validation(name, epochs, n, first, best):
    with (ROOT / "docs/records/learning_curves.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["run"] == name]
    assert [int(r["epoch"]) for r in rows] == list(range(1, epochs + 1))
    assert all(0 <= float(r["training_loss"]) < math.inf for r in rows)
    hits = [int(row["validation_exact"]) for row in rows]
    assert all(int(r["validation_size"]) == n for r in rows)
    assert min(hits) >= 0 and max(hits) == best
    assert hits.index(best) + 1 == first
