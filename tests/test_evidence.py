"""Check the public results without reading local images or private model files."""

import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_report_from_arbitrary_directory(tmp_path):
    report = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts/report_results.py")], cwd=tmp_path, text=True
    )
    assert "real1500: 220/225 = 97.8%" in report
    assert "pretrain: 0/45 = 0.0%" in report
    assert report.count("consistency only") == 2


def test_recorded_batch_timings():
    data = json.loads((ROOT / "docs/benchmark_final_cpu.json").read_text(encoding="utf-8"))
    assert [r["batch_size"] for r in data["results"]] == [1, 8, 16, 32]
    for row in data["results"]:
        assert 0 < row["p50_latency_ms"] <= row["p95_latency_ms"]
        rate = 1000 * row["batch_size"] / row["mean_latency_ms"]
        assert math.isclose(rate, row["throughput_images_per_second"], abs_tol=0.02)
