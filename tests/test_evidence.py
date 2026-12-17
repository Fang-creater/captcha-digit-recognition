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
    assert "18 position errors in 15 strings, multiple errors in 1..3" in report
    assert "5 position errors in 5 strings, multiple errors in 0..0" in report


def test_combinatorial_bounds():
    from itertools import product

    from scripts.report_results import agreement_bounds, error_summary

    # Enumerate every 3 x 4 matrix of Boolean agreements independently.
    for bits in product((0, 1), repeat=12):
        counts = [sum(bits[i::4]) for i in range(4)]
        wrong = [4 - sum(bits[i:i + 4]) for i in range(0, 12, 4)]
        exact = wrong.count(0)
        lower, upper = agreement_bounds(3, counts)
        assert lower <= exact <= upper
        errors, failed, fewest, most = error_summary(3, exact, counts)
        assert (errors, failed) == (sum(wrong), 3 - exact)
        assert fewest <= sum(x > 1 for x in wrong) <= most


def test_invalid_agreement_counts():
    import pytest

    from scripts.report_results import error_summary

    for exact in (26, 39):
        with pytest.raises(ValueError):
            error_summary(45, exact, [41, 42, 38, 41])


def test_recorded_batch_timings():
    data = json.loads((ROOT / "docs/benchmark_final_cpu.json").read_text(encoding="utf-8"))
    assert [r["batch_size"] for r in data["results"]] == [1, 8, 16, 32]
    for row in data["results"]:
        assert 0 < row["p50_latency_ms"] <= row["p95_latency_ms"]
        rate = 1000 * row["batch_size"] / row["mean_latency_ms"]
        assert math.isclose(rate, row["throughput_images_per_second"], abs_tol=0.02)
