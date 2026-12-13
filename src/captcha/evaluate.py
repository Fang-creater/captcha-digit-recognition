"""Evaluate a checkpoint on the held-out test split.

    python -m captcha.evaluate --config configs/default.yaml --checkpoint runs/best.pt
"""

from __future__ import annotations

import argparse
import json
import pathlib

import torch
from torch.utils.data import DataLoader

from .config import load_config
from .data import CaptchaDataset, build_transforms
from .metrics import confusion_matrices, per_digit_accuracy, sequence_accuracy
from .model import CaptchaCNN
from .train import pick_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default="runs/best.pt")
    parser.add_argument("--split", default=None, help="override test CSV")
    parser.add_argument("--output", default="runs/eval.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = pick_device(cfg.training.device)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    digits = checkpoint.get("digits", 4)
    model = CaptchaCNN(
        width=checkpoint.get("width", cfg.model.width),
        dropout=checkpoint.get("dropout", cfg.model.dropout),
        digits=digits,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    test_dataset = CaptchaDataset(
        args.split or cfg.data.test_csv,
        transform=build_transforms(cfg, train=False),
        width=cfg.data.width,
        height=cfg.data.height,
        length=digits,
    )
    loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)

    logits_all: list[torch.Tensor] = []
    targets_all: list[torch.Tensor] = []
    with torch.no_grad():
        for images, targets in loader:
            logits_all.append(model(images.to(device)).cpu())
            targets_all.append(targets)
    logits = torch.cat(logits_all)
    targets = torch.cat(targets_all)

    results = {
        "checkpoint": str(args.checkpoint),
        "split": str(args.split or cfg.data.test_csv),
        "count": int(targets.shape[0]),
        "sequence_accuracy": sequence_accuracy(logits, targets),
        "per_digit_accuracy": per_digit_accuracy(logits, targets),
        "confusion_matrices": confusion_matrices(logits, targets),
    }

    output = pathlib.Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({key: results[key] for key in results if key != "confusion_matrices"}, indent=2))
    print(f"full report (incl. confusion matrices) -> {output}")


if __name__ == "__main__":
    main()
