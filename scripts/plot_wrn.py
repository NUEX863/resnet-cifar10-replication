"""Summarize actual WRN logs and existing ResNet baselines; never invent scores."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.wrn_utils import ROOT, read_json, sha256, write_json

COLORS = {2: "#0072B2", 4: "#D55E00", 6: "#009E73", 8: "#CC79A7"}
FIELDS = ["model", "test_error", "params", "epoch", "updates", "complete", "protocol", "train_seconds", "evaluation_seconds"]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def report(output, baseline_dir):
    output, baseline_dir = Path(output), Path(baseline_dir)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rows, histories, provenance = [], {}, {}
    for model, params in (("resnet20", 269722), ("resnet56", 853018)):
        completion = baseline_dir / model / "complete.json"
        configuration = baseline_dir / model / "config.json"
        if not completion.exists() or not configuration.exists():
            print(f"Baseline unavailable, omitted: {model}")
            continue
        completed = read_json(completion)
        config = read_json(configuration)
        if completed["step"] != config["steps"]:
            raise ValueError(f"Incomplete baseline: {model}")
        final = completed["final"]
        if final["test_count"] != 10000 or abs(final["test_error"] - 100 * final["test_wrong"] / 10000) > 1e-8:
            raise ValueError(f"Inconsistent baseline test count: {model}")
        rows.append(dict(model=model.replace("resnet", "ResNet-"), test_error=final["test_error"],
                         params=params, epoch=final["epoch"], updates=completed["step"], complete=True,
                         protocol="Historical ResNet: pixel mean; 64k updates; seed 1"))
        provenance[model] = {"result": str(completion.resolve()), "sha256": sha256(completion),
                             "config_sha256": sha256(configuration),
                             "parameter_source": "Original CIFAR-10 architecture: src/resnet.py"}
    for k in (2, 4, 6, 8):
        directory = output / f"wrn16_{k}"
        if not (directory / "history.json").exists():
            continue
        history = read_json(directory / "history.json")
        if not history:
            continue
        config = read_json(directory / "config.json")
        final = history[-1]
        if final["test_count"] != 10000 or abs(final["test_error"] - final["test_wrong"] / 100) > 1e-8:
            raise ValueError(f"Inconsistent WRN test metrics: k={k}")
        complete = final["updates"] == config["recipe"]["steps"]
        rows.append(dict(model=config["model"], test_error=final["test_error"], params=config["params"],
                         epoch=final["epoch"], updates=final["updates"], complete=complete,
                         protocol=config["recipe"]["protocol"],
                         train_seconds=sum(r["train_seconds"] for r in history),
                         evaluation_seconds=sum(r["evaluation_seconds"] for r in history)))
        histories[k] = history
        provenance[config["model"]] = {"history_sha256": sha256(directory / "history.json"),
                                        "config_sha256": sha256(directory / "config.json")}
    completed_rows = [row for row in rows if row["complete"]]
    write_csv(output / "progress.csv", rows)
    write_csv(output / "comparison.csv", completed_rows)
    write_json(output / "summary.json", {"latest": rows, "completed_only": completed_rows, "sources": provenance})
    note = "Matched inputs and optimization: 64k updates, seed 1; block and initialization designs differ."
    if completed_rows:
        labels = [row["model"] for row in completed_rows]
        palette = ["#777777" if "ResNet" in row["model"] else COLORS[int(row["model"].split("-")[-1])]
                   for row in completed_rows]
        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.bar(labels, [row["test_error"] for row in completed_rows], color=palette)
        ax.bar_label(bars, fmt="%.2f%%", padding=4)
        ax.set(ylabel="Test error (%)", title="CIFAR-10: completed models")
        ax.set_ylim(0, max(row["test_error"] for row in completed_rows) * 1.25)
        ax.tick_params(axis="x", rotation=15)
        fig.text(0.5, -0.02, note, ha="center", fontsize=8)
        save_figure(fig, figures / "test_error_comparison")
        fig, ax = plt.subplots(figsize=(9, 5))
        for row, color in zip(completed_rows, palette):
            ax.scatter(row["params"] / 1e6, row["test_error"], color=color, s=70)
            ax.annotate(row["model"], (row["params"] / 1e6, row["test_error"]), xytext=(5, 7), textcoords="offset points")
        ax.set(xlabel="Trainable parameters (millions; logarithmic axis)", ylabel="Test error (%)",
               title="CIFAR-10: model size and test error", xscale="log")
        ax.margins(x=0.25, y=0.25)
        ax.grid(alpha=0.2)
        fig.text(0.5, -0.02, note, ha="center", fontsize=8)
        save_figure(fig, figures / "parameters_vs_error")
        fig, ax = plt.subplots(figsize=(9, max(2.8, 0.45 * len(completed_rows) + 1.5)))
        ax.axis("off")
        table = ax.table(cellText=[[r["model"], f"{r['test_error']:.2f}%", f"{r['params']:,}"] for r in completed_rows],
                         colLabels=["Model", "Test error", "Parameters"], loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 1.7)
        ax.set_title("CIFAR-10: final test error and parameter count", pad=15)
        fig.text(0.5, 0, note, ha="center", fontsize=8)
        save_figure(fig, figures / "comparison_table")
    for pair in ((2, 4), (6, 8)):
        present = [k for k in pair if k in histories]
        if not present:
            continue
        fig, ax = plt.subplots(figsize=(9, 5))
        for k in present:
            history = histories[k]
            ax.plot([r["updates"] / 391 for r in history], [r["test_error"] for r in history],
                    color=COLORS[k], linestyle="-" if k == pair[0] else "--", linewidth=1.4,
                    label=f"WRN-16-{k} (latest epoch {history[-1]['epoch']})")
        ax.set(xlabel="Epoch (391 updates per full epoch)", ylabel="Test error (%)", xlim=(0, 64000 / 391), ylim=(0, 20),
               title="WRN: test error (0-20% detail view)")
        ax.set_xticks(range(0, 161, 20))
        updates_axis = ax.secondary_xaxis("top", functions=(lambda epoch: epoch * 391, lambda step: step / 391))
        updates_axis.set_xlabel("Parameter updates")
        updates_axis.set_xticks([0, 16000, 32000, 48000, 64000])
        ax.grid(alpha=0.2)
        ax.legend()
        fig.text(0.5, -0.02, "All values remain in history.json; errors above 20% are outside this view.", ha="center", fontsize=8)
        save_figure(fig, figures / f"test_curves_k{pair[0]}_k{pair[1]}")
    lines = ["# WRN experiment results", "", note, "",
             "Primary score: exactly 64,000 updates. The final (164th) epoch is partial. Incomplete runs appear only in progress.csv and learning curves.", ""]
    for row in rows:
        status = "complete" if row["complete"] else "partial"
        lines.append(f"- {row['model']}: epoch {row['epoch']}, {row['updates']:,} updates, {status}; test error {row['test_error']:.2f}%; {row['params']:,} parameters.")
        if "train_seconds" in row:
            duration = row["train_seconds"] + row["evaluation_seconds"]
            lines.append(f"  Training plus evaluation: {duration / 3600:.2f} hours; mean {duration / row['epoch']:.1f} seconds per recorded interval (last interval may be partial; excludes data loading and checkpoint writes).")
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved report and figures: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/wrn_resnet_protocol_seed1")
    parser.add_argument("--baseline-dir", type=Path, default=ROOT / "results/zhou_seed1_20261115")
    args = parser.parse_args()
    report(args.output, args.baseline_dir)


if __name__ == "__main__":
    main()
