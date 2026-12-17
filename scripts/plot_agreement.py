"""Plot original-label results using only the aggregate CSV and Matplotlib."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report_results import ROOT, wilson

INK = "#152d45"
GREY = "#435d71"
TEAL = "#00766f"
BLUE = "#3653be"


def main():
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
    dest = ROOT / "docs/figures/agreement.png"
    dest.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest, dpi=135, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
