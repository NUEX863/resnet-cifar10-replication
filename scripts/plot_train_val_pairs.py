"""Plot saved epoch-level train/test errors; val denotes the test split here."""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "zhou_seed1_20261115"
OUTPUT = SOURCE / "train_val_pairs_complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    histories = {}
    for name in ("plain20", "plain56", "resnet20", "resnet56"):
        rows = json.loads((SOURCE / name / "history.json").read_text(encoding="utf-8"))
        if not rows or [row["epoch"] for row in rows] != list(range(1, len(rows) + 1)):
            raise ValueError(f"Expected consecutive epochs: {name}")
        if args.require_complete and rows[-1]["step"] != 64000:
            raise ValueError(f"Training budget not complete: {name}")
        for row in rows:
            for key in ("train_error", "test_error"):
                if not 0 <= row[key] <= 100:
                    raise ValueError(f"Invalid error rate: {name}, {key}")
        histories[name] = rows
    endpoints = {(rows[-1]["epoch"], rows[-1]["step"]) for rows in histories.values()}
    if len(endpoints) != 1:
        raise ValueError("Models must have matching training budgets")
    final_epoch, final_step = endpoints.pop()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    for family, title in (("plain", "Plain-20 vs Plain-56"), ("resnet", "ResNet-20 vs ResNet-56")):
        figure, axis = plt.subplots(figsize=(12, 6.5))
        figure.subplots_adjust(left=0.08, right=0.98, top=0.74, bottom=0.20)
        for depth, style in ((20, "-"), (56, "--")):
            rows = histories[f"{family}{depth}"]
            label = f"{'Plain' if family == 'plain' else 'ResNet'}-{depth}"
            for key, split, color in (("train_error", "train", "#2166ac"), ("test_error", "val", "#d66000")):
                axis.plot([row["epoch"] for row in rows], [row[key] for row in rows],
                          color=color, linestyle=style, linewidth=1.8, marker=None,
                          label=f"{label} {split}  ({rows[-1][key]:.3f}% at epoch {final_epoch})")
        axis.set(xlim=(0, final_epoch), ylim=(0, 20),
                 xlabel="Epoch", ylabel="Classification error (%)")
        axis.set_yticks(np.arange(0, 20.1, 2.5))
        axis.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
        axis.set_xticks([0] + list(range(20, final_epoch - 9, 20)) + [final_epoch])
        reference = histories[f"{family}20"]
        update_ticks = [value for value in (0, 10000, 20000, 32000, 48000) if value < final_step] + [final_step]
        update_positions = np.interp(update_ticks, [0] + [row["step"] for row in reference],
                                     [0] + [row["epoch"] for row in reference])
        update_axis = axis.twiny()
        update_axis.set_xlim(axis.get_xlim())
        update_axis.set_xticks(update_positions, [f"{value / 10000:g}" for value in update_ticks])
        update_axis.set_xlabel("Parameter updates (×10,000)", labelpad=9)
        update_axis.spines[["left", "right", "bottom"]].set_visible(False)
        axis.grid(alpha=0.20)
        for level in (5, 10):
            axis.axhline(level, color="#888888", linestyle="--", linewidth=0.9, zorder=0)
        axis.spines[["top", "right"]].set_visible(False)
        handles, labels = axis.get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.925),
                      ncol=2, frameon=False, fontsize=10, handlelength=3.5)
        figure.suptitle(title, fontsize=19, weight="bold", y=0.99)
        figure.text(0.07, 0.113, "Solid: 20-layer. Dashed: 56-layer. Blue: train. Orange: val (CIFAR-10 test split).", fontsize=10)
        figure.text(0.07, 0.073, "Displayed y-range: 0–20%. Early errors above 20% are outside the view; data are not altered or smoothed.", fontsize=9)
        figure.text(0.07, 0.033, f"Seed 1 • {final_epoch} recorded epochs / {final_step:,} updates • Final epoch is partial at the update limit.", fontsize=9)
        figure.savefig(OUTPUT / f"{family}20_56_train_val.png", dpi=220, facecolor="white")
        figure.savefig(OUTPUT / f"{family}20_56_train_val_preview.png", dpi=85, facecolor="white")
        plt.close(figure)
        print(OUTPUT / f"{family}20_56_train_val.png")


if __name__ == "__main__":
    main()
