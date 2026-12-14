#!/usr/bin/env python3
"""Generate figures for the README / application (dataset, frames, training, errors, architecture).

    python scripts/make_figures.py --checkpoint runs/finetune/best.pt --eval runs/eval.json

Figures are written to docs/figures/. The prediction CSV (runs/real_predictions.csv) is useful
for spotting a mislabelled sample: errors and low-confidence predictions are listed at the end.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageSequence

from captcha.config import load_config
from captcha.data import build_transforms, load_captcha_image
from captcha.model import CaptchaCNN


def load_labels(path: pathlib.Path) -> list[tuple[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        rows = []
        for row in csv.DictReader(handle):
            image = (row.get("image") or row.get("path") or "").strip()
            label = (row.get("label") or "").strip()
            if image and label:
                rows.append((image, label))
        return rows


def figure_dataset_examples(labels: list[tuple[str, str]], out: pathlib.Path) -> None:
    fig, axes = plt.subplots(4, 5, figsize=(10, 5.4))
    for axis, (image_name, label) in zip(axes.flat, labels[:20]):
        image = load_captcha_image(pathlib.Path("data/raw_real") / image_name)
        axis.imshow(image)
        axis.set_title(label, fontsize=11)
        axis.axis("off")
    for axis in axes.flat[len(labels[:20]):]:
        axis.axis("off")
    fig.suptitle(f"Real captchas (frames averaged), {len(labels)} labelled samples", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "dataset_examples.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def figure_frame_averaging(image_name: str, label: str, out: pathlib.Path) -> None:
    path = pathlib.Path("data/raw_real") / image_name
    with Image.open(path) as image:
        frames = [frame.convert("RGB") for frame in ImageSequence.Iterator(image)]
    averaged = load_captcha_image(path)

    fig, axes = plt.subplots(1, len(frames) + 1, figsize=(2.2 * (len(frames) + 1), 2.4))
    for index, frame in enumerate(frames):
        axes[index].imshow(frame)
        axes[index].set_title(f"frame {index + 1}", fontsize=9)
        axes[index].axis("off")
    axes[-1].imshow(averaged)
    axes[-1].set_title(f"averaged → {label}", fontsize=10, color="crimson")
    axes[-1].axis("off")
    fig.suptitle("The captcha is animated; averaging frames reveals all four digits", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "frame_averaging.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def figure_training(out: pathlib.Path) -> None:
    series = []
    labels = {"realonly": "300 labels", "real1500": "1500 labels"}
    for name in ("realonly", "real1500"):
        path = pathlib.Path("runs") / name / "metrics.json"
        if path.exists():
            series.append((labels[name], json.loads(path.read_text(encoding="utf-8"))))
    if not series:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for name, metrics in series:
        history = metrics["history"]
        epochs = [row["epoch"] for row in history]
        axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label=name)
        axes[1].plot(epochs, [row["val_sequence_accuracy"] for row in history], marker="o", label=name)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("training loss")
    axes[0].set_title("Loss")
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("whole-string accuracy")
    axes[1].set_title("Validation accuracy")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def figure_confusion(eval_path: pathlib.Path, out: pathlib.Path) -> None:
    if not eval_path.exists():
        return
    report = json.loads(eval_path.read_text(encoding="utf-8"))
    matrices = report.get("confusion_matrices")
    if not matrices:
        return
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    for position, matrix in enumerate(matrices):
        array = np.asarray(matrix)
        axes[position].imshow(array, cmap="Blues")
        axes[position].set_title(f"digit {position + 1}")
        axes[position].set_xticks(range(10))
        axes[position].set_yticks(range(10))
        axes[position].set_xlabel("predicted")
        axes[position].set_ylabel("true")
    fig.suptitle(
        f"Confusion matrices on real test set (n={report.get('count')}, "
        f"whole-string={report.get('sequence_accuracy', 0):.2%})",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def predict_all(
    checkpoint: pathlib.Path,
    labels: list[tuple[str, str]],
    config_path: str,
    out: pathlib.Path,
) -> list[dict]:
    if not checkpoint.exists():
        return []
    cfg = load_config(config_path)
    device = torch.device("cpu")
    saved = torch.load(checkpoint, map_location="cpu")
    digits = saved.get("digits", 4)
    model = CaptchaCNN(width=saved["width"], dropout=saved["dropout"], digits=digits)
    model.load_state_dict(saved["model_state"])
    model.eval()
    transform = build_transforms(cfg, train=False)

    rows = []
    with torch.no_grad():
        for image_name, label in labels:
            image = load_captcha_image(pathlib.Path("data/raw_real") / image_name)
            tensor = transform(image).unsqueeze(0)
            logits = model(tensor)[0]
            probs = torch.softmax(logits, dim=1)
            prediction = "".join(str(int(index)) for index in logits.argmax(dim=1))
            confidence = float(probs.max(dim=1).values.mean())
            loss = float(
                -torch.log(probs[range(digits), torch.tensor([int(char) for char in label])] + 1e-9).mean()
            )
            rows.append(
                {
                    "image": image_name,
                    "label": label,
                    "prediction": prediction,
                    "confidence": confidence,
                    "correct": prediction == label,
                    "loss": loss,
                }
            )

    rows.sort(key=lambda row: (row["correct"], -row["loss"]))
    with open("runs/real_predictions.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    figure_errors(rows, out)
    print("\nMost suspicious labels (wrong prediction or high loss):")
    for row in rows[:12]:
        print(
            f"  {row['image']}  true={row['label']} pred={row['prediction']} "
            f"conf={row['confidence']:.3f} loss={row['loss']:.3f}"
        )
    return rows


def figure_errors(rows: list[dict], out: pathlib.Path) -> None:
    wrong = [row for row in rows if not row["correct"]]
    if wrong:
        suspicious = wrong[:8]
        title = "Failure cases on the real data"
    else:
        suspicious = sorted(rows, key=lambda row: row["confidence"])[:8]
        title = "Lowest-confidence predictions after label QA (hard cases)"
    if not suspicious:
        return
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for axis, row in zip(axes.flat, suspicious):
        image = load_captcha_image(pathlib.Path("data/raw_real") / row["image"])
        axis.imshow(image)
        axis.set_title(f"true {row['label']}\npred {row['prediction']}", fontsize=9)
        axis.axis("off")
    for axis in axes.flat[len(suspicious):]:
        axis.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "error_examples.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def figure_architecture(out: pathlib.Path) -> None:
    fig, axis = plt.subplots(figsize=(12, 2.8))
    axis.axis("off")
    blocks = [
        ("input\n90×58×3", 0.02, 0.55, 0.13, 0.3, "#e8eefc"),
        ("conv ×4\n3→32→64→128→192", 0.18, 0.55, 0.19, 0.3, "#dce8fb"),
        ("pool 2×3\n+ flatten", 0.40, 0.55, 0.13, 0.3, "#e8eefc"),
        ("FC 256\n+ dropout", 0.56, 0.55, 0.13, 0.3, "#dce8fb"),
        ("4 heads\n256→10 each", 0.72, 0.55, 0.16, 0.3, "#fde9d8"),
        ("digits\n[B,4,10]", 0.91, 0.55, 0.08, 0.3, "#e8eefc"),
    ]
    for text, x, y, width, height, color in blocks:
        axis.add_patch(plt.Rectangle((x, y), width, height, facecolor=color, edgecolor="#555"))
        axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=9)
    for start in (0.15, 0.37, 0.53, 0.69, 0.88):
        axis.annotate("", xy=(start + 0.025, 0.7), xytext=(start, 0.7), arrowprops=dict(arrowstyle="->"))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    fig.suptitle("CaptchaCNN: shared trunk + one 10-way head per digit", fontsize=12)
    fig.savefig(out / "architecture.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def figure_real_vs_synthetic(synthetic_csv: pathlib.Path, out: pathlib.Path) -> None:
    if not synthetic_csv.exists():
        return
    synthetic_rows = load_labels(synthetic_csv)[:4]
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.2))
    for axis, (image_name, label) in zip(axes[0], load_labels(pathlib.Path("data/labels.csv"))[:4]):
        axis.imshow(load_captcha_image(pathlib.Path("data/raw_real") / image_name))
        axis.set_title(f"real {label}", fontsize=9)
        axis.axis("off")
    for axis, (image_name, label) in zip(axes[1], synthetic_rows):
        with Image.open(image_name) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(f"synthetic {label}", fontsize=9)
        axis.axis("off")
    for axis in axes.flat:
        axis.axis("off")
    fig.suptitle("Real (frames averaged) vs synthetic samples", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "real_vs_synthetic.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/real1500/best.pt")
    parser.add_argument("--eval", default="runs/eval1500.json")
    parser.add_argument("--labels", default="data/labels.csv")
    parser.add_argument("--synthetic", default="data/synthetic/labels.csv")
    parser.add_argument("--config", default="configs/real1500.yaml")
    parser.add_argument("--out", default="docs/figures")
    args = parser.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = load_labels(pathlib.Path(args.labels))

    figure_dataset_examples(labels, out)
    figure_frame_averaging(labels[0][0], labels[0][1], out)
    figure_real_vs_synthetic(pathlib.Path(args.synthetic), out)
    figure_architecture(out)
    figure_training(out)
    figure_confusion(pathlib.Path(args.eval), out)
    predict_all(pathlib.Path(args.checkpoint), labels, args.config, out)
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
