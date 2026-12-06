"""Compare completed A/B/C runs using recorded final test errors."""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/resnet34_abc_seed1"
OUTPUT = SOURCE / "figures"
OPTIONS = ("A", "B", "C")
COLORS = ("#377eb8", "#e68613", "#16856b")


def load_results():
    configs, histories = {}, {}
    summary = {r["model"]: r for r in json.loads((SOURCE / "summary.json").read_text())}
    for option in OPTIONS:
        configs[option] = json.loads((SOURCE / option / "config.json").read_text())
        rows = json.loads((SOURCE / option / "history.json").read_text())
        assert [r["epoch"] for r in rows] == list(range(1, 165)), option
        assert [r["step"] for r in rows] == [min(e * 391, 64000) for e in range(1, 165)], option
        assert configs[option]["steps"] == rows[-1]["step"] == 64000
        for row in rows:
            for split, count in (("train", 50000), ("test", 10000)):
                assert row[split + "_count"] == count
                for k in (1, 5):
                    prefix = f"{split}_top{k}_"
                    assert math.isclose(row[prefix + "error"], 100 * row[prefix + "wrong"] / count, abs_tol=1e-9)
                assert row[split + "_top5_wrong"] <= row[split + "_top1_wrong"]
        saved = summary[f"ResNet-34{option}"]
        assert saved["complete"] and saved["params"] == configs[option]["params"]
        assert all(saved[k] == v for k, v in rows[-1].items())
        histories[option] = rows
    common = [{k: v for k, v in configs[o].items() if k not in ("option", "params")} for o in OPTIONS]
    assert common[0] == common[1] == common[2], "Training configurations differ"
    return configs, histories


def finish(figure, name):
    figure.savefig(OUTPUT / f"{name}.png", dpi=220, facecolor="white")
    figure.savefig(OUTPUT / f"{name}.svg", facecolor="white")
    plt.close(figure)


def main():
    configs, histories = load_results()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
    fig.subplots_adjust(left=.075, right=.98, top=.79, bottom=.24, wspace=.25)
    labels = [f"ResNet-34{o}" for o in OPTIONS]
    for ax, k, limit, tick in zip(axes, (1, 5), (7.5, .28), (1, .05)):
        values = [histories[o][-1][f"test_top{k}_error"] for o in OPTIONS]
        ax.bar(labels, values, color=COLORS, width=.58, zorder=3)
        for i, (o, value) in enumerate(zip(OPTIONS, values)):
            count = histories[o][-1][f"test_top{k}_wrong"]
            ax.text(i, value + limit * .022, f"{value:.2f}%\n{count} / 10,000", ha="center", fontsize=12,
                    weight="bold" if value == min(values) else "normal")
        ax.set(title=f"Top-{k} test error", ylabel="Error (%)", ylim=(0, limit))
        ax.yaxis.set_major_locator(MultipleLocator(tick))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f" if k == 1 else "%.2f"))
        ax.grid(axis="y", alpha=.2, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("ResNet-34 shortcut comparison on CIFAR-10", fontsize=19, weight="bold", y=.97)
    fig.text(.5, .87, "Final checkpoint | Seed 1 | 64,000 updates each | Lower is better", ha="center", fontsize=12)
    fig.text(.5, .13, "A: zero-padding    B: projection at dimension changes    C: projection at every block", ha="center", fontsize=11)
    fig.text(.5, .07, "Parameters:  A 21,108,298    B 21,282,122    C 22,201,290", ha="center", fontsize=11)
    fig.text(.5, .02, "Separate vertical scales; labels show errors on all 10,000 test images. Single-seed comparison.", ha="center", fontsize=10, color="#555555")
    finish(fig, "final_test_errors")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    fig.subplots_adjust(left=.065, right=.98, bottom=.23, top=.75, wspace=.23)
    for ax, k, limit in zip(axes, (1, 5), (20, 3)):
        for o, color, style in zip(OPTIONS, COLORS, ("-", "--", "-.")):
            rows = histories[o]
            value = rows[-1][f"test_top{k}_error"]
            ax.plot([r["epoch"] for r in rows], [r[f"test_top{k}_error"] for r in rows],
                    color=color, linestyle=style, linewidth=1.6, marker=None,
                    label=f"ResNet-34{o}  ({value:.2f}%)")
        ax.set(xlabel="Epoch", ylabel=f"Top-{k} test error (%)", xlim=(0, 164), ylim=(0, limit))
        ax.set_xticks([0, 40, 80, 120, 164])
        ax.legend(frameon=False, fontsize=10)
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
        top = ax.twiny()
        top.set_xlim(ax.get_xlim())
        rows = histories["A"]
        updates = [0, 16000, 32000, 48000, 64000]
        positions = np.interp(updates, [0] + [r["step"] for r in rows], [0] + [r["epoch"] for r in rows])
        top.set_xticks(positions, [str(s // 1000) for s in updates])
        top.set_xlabel("Parameter updates (thousands)", labelpad=8)
        for s in (32000, 48000):
            ax.axvline(positions[updates.index(s)], color="#999999", linewidth=.8, linestyle=":")
    fig.suptitle("ResNet-34 A/B/C: test error during training", fontsize=19, weight="bold", y=.98)
    fig.text(.5, .12, "Raw epoch evaluations; no smoothing or point markers. Dotted vertical lines: learning-rate reductions.", ha="center", fontsize=10)
    fig.text(.5, .065, "Displayed ranges: Top-1 0-20%, Top-5 0-3%. Earlier errors above these ranges are outside the view.", ha="center", fontsize=10)
    fig.text(.5, .02, "Seed 1 | 164 recorded epochs | Final epoch is partial at 64,000 updates | Full test split", ha="center", fontsize=10)
    finish(fig, "test_error_curves")
    print("Verified matching configurations, complete histories, summary consistency and error counts.")
    for o in OPTIONS:
        r = histories[o][-1]
        print(f"{o}: Top-1 {r['test_top1_error']:.2f}%, Top-5 {r['test_top5_error']:.2f}%, params {configs[o]['params']:,}")
    print(OUTPUT)


if __name__ == "__main__":
    main()
