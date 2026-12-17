"""Measure model-only inference latency and throughput reproducibly.

This tool deliberately excludes image decoding and GIF-frame averaging.  It reports the
cost of the deployed neural network separately, so preprocessing changes cannot be
mistaken for a model-speed improvement.

Examples:
    python scripts/benchmark_inference.py --checkpoint runs/final/best.pt
    python scripts/benchmark_inference.py --batch-sizes 1 8 16 32 --output runs/benchmark.json
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import statistics
import time
from typing import Any

import torch

from captcha.config import load_config
from captcha.model import CaptchaCNN


def model_parameter_count(model: torch.nn.Module) -> int:
    """Return the number of trainable parameters in *model*."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def percentile(values: list[float], fraction: float) -> float:
    """Compute a linearly interpolated percentile without an extra dependency."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def benchmark_batch(model: torch.nn.Module, image_shape: tuple[int, int, int], batch_size: int, warmup: int, runs: int) -> dict[str, float | int]:
    """Benchmark one batch size and return per-batch latency plus image throughput."""
    images = torch.randn(batch_size, *image_shape)
    with torch.inference_mode():
        for _ in range(warmup):
            model(images)
        timings: list[float] = []
        for _ in range(runs):
            started = time.perf_counter()
            model(images)
            timings.append((time.perf_counter() - started) * 1_000)

    mean_ms = statistics.mean(timings)
    return {
        "batch_size": batch_size,
        "mean_latency_ms": round(mean_ms, 3),
        "p50_latency_ms": round(percentile(timings, 0.50), 3),
        "p95_latency_ms": round(percentile(timings, 0.95), 3),
        "throughput_images_per_second": round(batch_size * 1_000 / mean_ms, 2),
    }


def load_model(checkpoint_path: str | None, width: int, dropout: float, digits: int) -> tuple[CaptchaCNN, dict[str, Any]]:
    """Create the configured architecture and, when supplied, load a checkpoint."""
    metadata: dict[str, Any] = {"checkpoint": checkpoint_path, "checkpoint_bytes": None}
    if checkpoint_path:
        # Checkpoints are local project artifacts and include configuration metadata,
        # so loading is intentionally explicit rather than relying on PyTorch's default.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        width = checkpoint.get("width", width)
        dropout = checkpoint.get("dropout", dropout)
        digits = checkpoint.get("digits", digits)
    model = CaptchaCNN(width=width, dropout=dropout, digits=digits).eval()
    if checkpoint_path:
        model.load_state_dict(checkpoint["model_state"])
        metadata["checkpoint_bytes"] = pathlib.Path(checkpoint_path).stat().st_size
    metadata.update({"width": width, "dropout": dropout, "digits": digits})
    return model, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CaptchaCNN inference on CPU.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None, help="optional trained checkpoint")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 16, 32])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads; report this with results")
    parser.add_argument("--output", default="runs/benchmark.json")
    args = parser.parse_args()
    if any(batch_size < 1 for batch_size in args.batch_sizes) or args.warmup < 0 or args.runs < 1 or args.threads < 1:
        raise ValueError("batch sizes, runs, and threads must be positive; warmup must be non-negative")

    cfg = load_config(args.config)
    torch.set_num_threads(args.threads)
    model, metadata = load_model(args.checkpoint, cfg.model.width, cfg.model.dropout, getattr(cfg.model, "digits", 4))
    image_shape = (3, cfg.data.height, cfg.data.width)
    report = {
        "scope": "model forward pass only; excludes image decoding and GIF-frame averaging",
        "image_shape": image_shape,
        "parameters": model_parameter_count(model),
        "cpu_threads": args.threads,
        "warmup_runs": args.warmup,
        "timed_runs_per_batch_size": args.runs,
        "environment": {"python": platform.python_version(), "pytorch": torch.__version__, "platform": platform.platform(), "processor": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown")},
        "model": metadata,
        "results": [benchmark_batch(model, image_shape, batch_size, args.warmup, args.runs) for batch_size in args.batch_sizes],
    }
    output = pathlib.Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"benchmark report -> {output}")


if __name__ == "__main__":
    main()
