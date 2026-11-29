"""Render the project's seven-depth architecture reference without model execution."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "architecture_reference"
DEPTHS = (18, 20, 34, 50, 56, 101, 152)
BLOCKS = ((2, 2, 2, 2), (3, 3, 3), (3, 4, 6, 3), (3, 4, 6, 3),
          (9, 9, 9), (3, 4, 23, 3), (3, 8, 36, 3))
PARAMETERS = (11689512, 269722, 21797672, 25557032, 853018, 44549160, 60192808)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 12})
    figure = plt.figure(figsize=(20, 13), facecolor="white")
    axis = figure.add_axes((0.035, 0.19, 0.93, 0.70))
    axis.set_xlim(0, 8)
    heights = [0.65, 0.75, 0.85, 0.65, 1.55, 1.55, 1.55, 1.55, 0.75, 0.7, 0.65, 0.65]
    total = sum(heights)
    axis.set_ylim(0, total)
    axis.axis("off")
    labels = ["Layer / setting", "Dataset / input", "conv1", "Max pooling",
              "conv2_x / stage 1", "conv3_x / stage 2", "conv4_x / stage 3",
              "conv5_x / stage 4", "Average pool / FC", "Shortcut", "Block counts",
              "Parameters"]
    for column in (2, 5):
        axis.add_patch(Rectangle((column, 0), 1, total, color="#edf5fb", linewidth=0))
    axis.add_patch(Rectangle((0, total - heights[0]), 8, heights[0], color="#e6e9ed", linewidth=0))
    centers = []
    top = total
    for index, height in enumerate(heights):
        centers.append(top - height / 2)
        axis.plot([0, 8], [top, top], color="#303944", linewidth=1.2 if index < 2 else 0.55)
        axis.text(0.5, centers[-1], labels[index], ha="center", va="center", fontsize=11,
                  weight="bold" if index == 0 else "normal")
        top -= height
    axis.plot([0, 8], [0, 0], color="#303944", linewidth=1.2)
    for boundary in range(9):
        axis.plot([boundary, boundary], [0, total], color="#a0a6ad", linewidth=0.5)
    for column, (depth, counts, parameters) in enumerate(zip(DEPTHS, BLOCKS, PARAMETERS), 1):
        cifar = depth in (20, 56)
        bottleneck = depth in (50, 101, 152)
        assert 2 + sum(counts) * (3 if bottleneck else 2) == depth
        values = {
            0: f"{depth}-layer",
            1: "CIFAR-10\n32 × 32 RGB" if cifar else "ImageNet\n224 × 224 RGB",
            2: "3 × 3, 16; stride 1\nOutput: 32 × 32" if cifar else "7 × 7, 64; stride 2\nOutput: 112 × 112",
            3: "None" if cifar else "3 × 3; stride 2\nOutput: 56 × 56",
            8: "Global average → 1 × 1\nFC: 64 → 10" if cifar else
               f"Global average → 1 × 1\nFC: {2048 if bottleneck else 512} → 1,000",
            9: "Option A\nsubsample + zero-pad" if cifar else "Option B\n1 × 1 projection*",
            10: " / ".join(str(count) for count in counts),
            11: f"{parameters:,}",
        }
        for row, value in values.items():
            axis.text(column + 0.5, centers[row], value, ha="center", va="center",
                      fontsize=11 if row != 0 else 15, weight="bold" if row == 0 else "normal",
                      linespacing=1.5)
        for stage in range(4):
            row = stage + 4
            if stage >= len(counts):
                axis.text(column + 0.5, centers[row], "—", ha="center", va="center", fontsize=18)
                continue
            channels = (16 if cifar else 64) * 2**stage
            size = (32 if cifar else 56) // 2**stage
            operations = ([f"1 × 1, {channels}", f"3 × 3, {channels}", f"1 × 1, {channels * 4}"]
                          if bottleneck else [f"3 × 3, {channels}"] * 2)
            center = centers[row] + 0.20
            half = 0.37 if bottleneck else 0.25
            for side, direction in ((column + 0.12, 1), (column + 0.69, -1)):
                axis.plot([side + direction * 0.035, side, side, side + direction * 0.035],
                          [center + half, center + half, center - half, center - half],
                          color="#303944", linewidth=0.9)
            axis.text(column + 0.405, center, "\n".join(operations), ha="center", va="center",
                      fontsize=12, linespacing=1.55)
            axis.text(column + 0.82, center, f"×{counts[stage]}", ha="center", va="center", fontsize=12)
            axis.text(column + 0.5, centers[row] - 0.52, f"Output: {size} × {size}",
                      ha="center", va="center", fontsize=10, color="#435366")
    figure.text(0.035, 0.953, "ResNet Architecture Reference", fontsize=25, weight="bold")
    figure.text(0.035, 0.92, "Project configurations • 18 / 20 / 34 / 50 / 56 / 101 / 152 layers",
                fontsize=13, color="#435366")
    notes = [
        "Blue columns: original CIFAR-10 ResNet-20/56 in src/resnet.py. Other columns: ImageNet mode in src/resnet_family.py.",
        "Each bracket is one residual block; ×n is its repetition count. A convolution entry gives kernel size and output channels.",
        "At stages 2–4 (CIFAR: 2–3), the first block downsamples with stride 2. Other block convolutions use stride 1.",
        "* Option B uses projection only when dimensions change. The earlier src/resnet_imagenet.py ResNet-34 uses Option A instead.",
        "Bottleneck default v1.5: stride 2 in the 3×3 convolution; variant='v1': stride 2 in the first 1×1 convolution.",
        "Depth = stem + block convolutions + classifier; shortcut projections and BN are excluded. BN/ReLU are omitted from cells.",
        "The classifier returns logits; apply softmax only to obtain probabilities. FLOPs are omitted because inputs and counting conventions differ.",
    ]
    for index, note in enumerate(notes):
        figure.text(0.035, 0.158 - index * 0.020, note, fontsize=10.7, color="#303944")
    for extension in ("png", "svg", "pdf"):
        figure.savefig(OUTPUT / f"resnet_architectures.{extension}", dpi=220, facecolor="white")
    figure.savefig(OUTPUT / "preview.png", dpi=90, facecolor="white")
    plt.close(figure)
    print(OUTPUT / "resnet_architectures.png")


if __name__ == "__main__":
    main()
