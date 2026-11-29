"""Export the completed four-model experiment as train/test tables."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.resnet import create_model

ROOT = Path(__file__).resolve().parents[1]


def render_table(headers, rows, title, note, destination):
    figure, axis = plt.subplots(figsize=(8, 3.5))
    axis.axis("off")
    table = axis.table(cellText=rows, colLabels=headers, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.85)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#b6c3ce")
        if row == 0:
            cell.set_facecolor("#e6eef6")
            cell.set_text_props(weight="bold")
    axis.set_title(title, fontsize=16, pad=12)
    figure.text(0.5, 0.04, note, ha="center", fontsize=9)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=220, facecolor="white")
    plt.close(figure)


def main():
    source = ROOT / "results/zhou_seed1_20261115"
    destination = source / "final_tables"
    destination.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        rows = []
        for name in ("resnet20", "resnet56", "plain20", "plain56"):
            history = json.loads((source / name / "history.json").read_text(encoding="utf-8"))
            final = history[-1]
            if final["step"] != 64000:
                raise ValueError(f"Incomplete budget: {name}")
            model = create_model(name, seed=1)
            params = sum(parameter.numel() for parameter in model.parameters())
            label = name.replace("resnet", "ResNet-").replace("plain", "Plain-")
            rows.append([label, f"{final[split + '_error']:.3f}", f"{params:,}"])
        headers = ["Model", f"{split.capitalize()} error (%)", "Params"]
        render_table(headers, rows, f"CIFAR-10 {split} error",
                     "Seed 1 | 64,000 updates | Final checkpoint | Full-split evaluation",
                     destination / f"{split}_error.png")
        lines = ["| " + " | ".join(headers) + " |", "|---|---:|---:|"]
        lines += ["| " + " | ".join(row) + " |" for row in rows]
        (destination / f"{split}_error.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
