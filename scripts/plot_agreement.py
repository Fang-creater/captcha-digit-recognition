"""Rebuild evaluation, learning and timing figures from public aggregate records."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report_results import ROOT, wilson

INK = "#152d45"
GREY = "#435d71"
TEAL = "#00766f"
BLUE = "#3653be"


def agreement():
    with (ROOT / "docs/evaluation_counts.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["run"]: row for row in csv.DictReader(stream)}

    fig, ax = plt.subplots(figsize=(11.5, 4.1))
    fig.subplots_adjust(left=0.225, right=0.815, top=0.735, bottom=0.145)
    fig.text(0.035, 0.886, "Agreement with original labels", fontsize=18, weight="bold", color=INK)
    fig.text(0.035, 0.799, "Each point requires all four positions to match. Lines show 95% Wilson intervals.",
             fontsize=11.5, color=GREY)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#dde6ec", linewidth=0.9)
    ax.set_axisbelow(True)
    ax.set_xlim(-1, 101)
    ax.set_ylim(-0.5, 4)
    ax.set_xticks(range(0, 101, 20), [f"{n}%" for n in range(0, 101, 20)])
    ax.set_yticks([])
    ax.tick_params(length=0, pad=7, labelsize=11, colors=GREY)
    ax.plot([-32, 124], [0.86, 0.86], color="#bfced9", clip_on=False, lw=1.1)
    for name, label, y in [
        ("pretrain", "Synthetic only", 3.45),
        ("finetune", "Synthetic, then real", 2.50),
        ("realonly", "Real only", 1.55),
        ("real1500", "Real, separate split", 0.14),
    ]:
        row = rows[name]
        total, correct = int(row["images"]), int(row["exact"])
        p = correct / total
        lo, hi = wilson(correct, total)
        color = TEAL if total == 45 else BLUE
        ax.errorbar(100 * p, y, xerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt="o", ms=8,
                    capsize=5, capthick=2, lw=2.3, color=color, clip_on=False)
        ax.text(-4, y, label, fontsize=11.5, color=INK, va="center", ha="right")
        ax.text(104, y, f"{correct}/{total}", fontsize=11.5, color=GREY, va="center")
        ax.text(127, y, f"{p:.1%}", fontsize=11.5, color=color, weight="bold", va="center", ha="right")
    save(fig, "agreement")


def panels(title, subtitle, headings):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    fig.subplots_adjust(left=0.077, right=0.962, bottom=0.165, top=0.68, wspace=0.27)
    fig.text(0.038, 0.895, title, weight="bold", color=INK, fontsize=18)
    fig.text(0.038, 0.811, subtitle, fontsize=11.5, color=GREY)
    for ax, heading in zip(axes, headings):
        ax.set_title(heading, loc="left", pad=10, weight="bold", fontsize=12, color=INK)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dde6ec", linewidth=0.9)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, labelsize=10.5, colors=GREY)
    return fig, axes


def save(fig, name):
    dest = ROOT / "docs" / "figures" / f"{name}.png"
    dest.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest, dpi=140, facecolor="white")
    plt.close(fig)


def validation():
    with (ROOT / "docs/records/learning_curves.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = panels(
        "Learning curves for the two annotated collections",
        "Each validation point measures agreement across all four digits. The collections use separate splits.",
        ["Training loss  ·  summed cross-entropy", "Validation  ·  exact matches"],
    )
    for name, color, label in [("real1500", TEAL, "1,500 images"), ("realonly", BLUE, "300 images")]:
        series = [row for row in rows if row["run"] == name]
        epochs = [int(row["epoch"]) for row in series]
        loss = [float(row["training_loss"]) for row in series]
        exact = [int(row["validation_exact"]) / int(row["validation_size"]) for row in series]
        axes[0].plot(epochs, loss, ".-", color=color, label=label, ms=4, lw=1.75)
        axes[1].plot(epochs, exact, ".-", color=color, label=label, ms=4, lw=1.75)
        axes[1].text(epochs[-1] + 1.7, exact[-1], f"{exact[-1]:.1%}", va="center",
                     color=color, weight="bold", fontsize=10.5)
    axes[0].legend(loc="upper right", fontsize=11, frameon=True, edgecolor="none", labelcolor=INK)
    axes[0].set_yticks(range(0, 11, 2))
    axes[0].set_xlim(0, 82)
    axes[1].set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    axes[1].set_xlim(0, 95)
    axes[1].set_ylim(-0.04, 1.068)
    for ax in axes:
        ax.set_xlabel("Epoch", fontsize=11, color=GREY, labelpad=6)
        ax.set_xticks(range(0, 81, 20))
    save(fig, "validation")


def timing():
    report = json.loads((ROOT / "docs/benchmark_final_cpu.json").read_text(encoding="utf-8"))
    fig, (left, right) = panels(
        "CPU latency and throughput",
        "Single thread   /   20 warm-up passes   /   100 timed passes per batch size   /   Preallocated inputs",
        ["Batch latency  ·  milliseconds", "Throughput  ·  images per second"],
    )
    rows = report["results"]
    sizes = [r["batch_size"] for r in rows]
    x = list(range(len(rows)))
    for key, offset, color, label in [("p50_latency_ms", -0.17, TEAL, "Median"),
                                       ("p95_latency_ms", 0.17, BLUE, "95th percentile")]:
        left.bar([v + offset for v in x], [r[key] for r in rows], width=0.31, color=color, label=label)
    left.legend(loc="upper left", fontsize=10.5, frameon=True, edgecolor="none", labelcolor=INK)
    left.set_yticks(range(0, 251, 50))
    bars = right.bar(x, [r["throughput_images_per_second"] for r in rows], color=TEAL, width=0.56)
    right.bar_label(bars, fmt="%.2f", fontsize=11, padding=4, color=INK)
    right.set_ylim(0, 158)
    for ax in (left, right):
        ax.set_xticks(x, labels=sizes)
        ax.set_xlabel("Images per batch", fontsize=11, color=GREY, labelpad=6)
    save(fig, "latency")


if __name__ == "__main__":
    agreement()
    validation()
    timing()
