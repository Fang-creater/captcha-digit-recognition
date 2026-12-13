"""Train a fixed-length digit captcha CNN (4 digits for HUSTPass).

Example:
    python -m captcha.train --config configs/default.yaml
    python -m captcha.train --config configs/smoke.yaml --limit 200
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import load_config, seed_everything
from .data import CaptchaDataset, build_transforms
from .metrics import per_digit_accuracy, sequence_accuracy
from .model import CaptchaCNN


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    logits_all: list[torch.Tensor] = []
    targets_all: list[torch.Tensor] = []
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            logits = model(images).cpu()
            logits_all.append(logits)
            targets_all.append(targets)
    logits = torch.cat(logits_all)
    targets = torch.cat(targets_all)
    return {
        "sequence_accuracy": sequence_accuracy(logits, targets),
        "per_digit_accuracy": per_digit_accuracy(logits, targets),
        "count": int(targets.shape[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--limit", type=int, default=0, help="debug: limit training samples")
    parser.add_argument("--init", default=None, help="optional checkpoint to initialise weights from")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    device = pick_device(cfg.training.device)
    threads = getattr(cfg.training, "threads", 0)
    if threads:
        torch.set_num_threads(int(threads))
    digits = getattr(cfg.model, "digits", 4)

    train_dataset = CaptchaDataset(
        cfg.data.train_csv,
        transform=build_transforms(cfg, train=True),
        width=cfg.data.width,
        height=cfg.data.height,
        length=digits,
    )
    val_dataset = CaptchaDataset(
        cfg.data.val_csv,
        transform=build_transforms(cfg, train=False),
        width=cfg.data.width,
        height=cfg.data.height,
        length=digits,
    )
    if args.limit:
        train_dataset.rows = train_dataset.rows[: args.limit]

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=max(1, cfg.training.batch_size),
        shuffle=False,
        num_workers=cfg.training.num_workers,
    )

    model = CaptchaCNN(width=cfg.model.width, dropout=cfg.model.dropout, digits=digits).to(device)
    if args.init:
        initial = torch.load(args.init, map_location="cpu")
        model.load_state_dict(initial["model_state"])
        print(f"initialised from {args.init}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.training.epochs))

    run_dir = pathlib.Path(cfg.output.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = pathlib.Path(cfg.output.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    best_accuracy = -1.0
    history: list[dict] = []
    started = time.time()

    for epoch in range(1, cfg.training.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            loss = sum(criterion(logits[:, position], targets[:, position]) for position in range(digits))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            seen += images.size(0)

        scheduler.step()
        validation = evaluate_model(model, val_loader, device)
        record = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, seen),
            "val_sequence_accuracy": validation["sequence_accuracy"],
            "val_per_digit_accuracy": validation["per_digit_accuracy"],
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(record)
        print(
            f"epoch {epoch:02d} loss={record['train_loss']:.4f} "
            f"val_seq={record['val_sequence_accuracy']:.4f} "
            f"val_digit={validation['per_digit_accuracy']}"
        )

        if validation["sequence_accuracy"] > best_accuracy:
            best_accuracy = validation["sequence_accuracy"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg.__dict__,
                    "width": cfg.model.width,
                    "dropout": cfg.model.dropout,
                    "digits": digits,
                    "metrics": record,
                },
                checkpoint,
            )

    summary = {
        "config": str(args.config),
        "device": str(device),
        "best_val_sequence_accuracy": best_accuracy,
        "epochs": cfg.training.epochs,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "elapsed_seconds": round(time.time() - started, 2),
        "history": history,
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved checkpoint to {checkpoint}")
    print(f"metrics written to {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
