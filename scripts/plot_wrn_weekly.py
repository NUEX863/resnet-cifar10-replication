"""Plot the completed k=2/4/6 width comparisons in two readable panels."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.plot_wrn import COLORS, save_figure
from src.wrn_utils import ROOT, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/wrn_resnet_protocol_seed1")
    args = parser.parse_args()
    histories = {}
    recipes = []
    for width in (2, 4, 6):
        folder = args.output / f"wrn16_{width}"
        config = read_json(folder / "config.json")
        history = read_json(folder / "history.json")
        if not history or history[-1]["updates"] != 64000:
            raise ValueError(f"Expected completed 64,000-update experiment for k={width}")
        if any(row["test_count"] != 10000 or abs(row["test_error"] - row["test_wrong"] / 100) > 1e-9 for row in history):
            raise ValueError(f"Inconsistent test metrics for k={width}")
        histories[width] = history
        recipes.append(config["recipe"])
    if not all(recipe == recipes[0] for recipe in recipes):
        raise ValueError("Completed WRN experiments do not share the same recipe")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, pair in zip(axes, ((2, 4), (4, 6))):
        for width, style in zip(pair, ("-", "--")):
            history = histories[width]
            final = history[-1]["test_error"]
            ax.plot([row["updates"] / 1000 for row in history], [row["test_error"] for row in history],
                    color=COLORS[width], linestyle=style, linewidth=1.4,
                    label=f"WRN-16-{width}: final {final:.2f}%")
        ax.set(xlim=(0, 64), ylim=(0, 20), xlabel="Parameter updates (thousands)",
               title=f"Width comparison: k={pair[0]} vs k={pair[1]}")
        ax.set_xticks([0, 16, 32, 48, 64])
        ax.set_yticks([0, 5, 10, 15, 20])
        ax.grid(alpha=.2)
        for step in (32, 48):
            ax.axvline(step, color="gray", linestyle=":", linewidth=.9)
        secondary = ax.secondary_xaxis("top", functions=(lambda x: x * 1000 / 391, lambda x: x * 391 / 1000))
        secondary.set_xlabel("Epoch (391 updates per full epoch)")
        secondary.set_xticks([0, 40, 80, 120, 160])
        ax.legend(loc="upper right")
    axes[0].set_ylabel("Test error (%)")
    fig.suptitle("CIFAR-10 WRN extension: completed width experiments", fontsize=16, y=1.03)
    fig.text(.5, -.05, "Seed 1 | 64,000 updates | No dropout | 0-20% detail view; full measurements retained in history.json",
             ha="center", fontsize=10)
    fig.tight_layout()
    destination = args.output / "figures/test_curves_completed"
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, destination)
    print(f"Saved {destination}.png and .svg")


if __name__ == "__main__":
    main()
