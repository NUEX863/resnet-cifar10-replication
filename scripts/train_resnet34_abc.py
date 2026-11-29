"""Train CIFAR-10 ResNet-34 A/B/C sequentially, with matched main-branch seeds.

This is a CIFAR-10 adaptation, not the ImageNet Table 3 experiment.
Run from project root: python -m scripts.train_resnet34_abc --help
"""

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn

from src.resnet34_shortcuts import create_model
from scripts.zhou_cifar10_experiment import Data, augment_batch, configure, learning_rate, run_lock, save_checkpoint, sha256
from scripts.zhou_plot_comparison import write_json
from scripts.export_error_tables import render_table

ROOT = Path(__file__).resolve().parents[1]


def wrong_counts(logits, labels):
    predictions = logits.topk(5, dim=1).indices
    matches = predictions.eq(labels[:, None])
    return (~matches[:, 0]).sum(), (~matches.any(dim=1)).sum()


@torch.inference_mode()
def evaluate(model, images, labels, mean, batch_size):
    model.eval()
    wrong1 = torch.zeros((), dtype=torch.long, device=images.device)
    wrong5 = torch.zeros_like(wrong1)
    for start in range(0, len(labels), batch_size):
        batch = images[start:start + batch_size].float() - mean
        logits = model(batch)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Nonfinite evaluation output")
        errors1, errors5 = wrong_counts(logits, labels[start:start + batch_size])
        wrong1 += errors1
        wrong5 += errors5
    count = len(labels)
    return dict(count=count, top1_wrong=wrong1.item(), top5_wrong=wrong5.item(),
                top1_error=100 * wrong1.item() / count, top5_error=100 * wrong5.item() / count)


def summarize(output):
    rows = []
    for option in ("A", "B", "C"):
        directory = output / option
        if not (directory / "history.json").exists():
            continue
        history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        final = history[-1]
        rows.append(dict(model=f"ResNet-34{option}", params=config["params"], **final,
                         complete=final["step"] == config["steps"]))
    write_json(output / "summary.json", rows)
    lines = ["# CIFAR-10 ResNet-34 A/B/C", "", "Final/latest fixed-budget checkpoints; single-view test evaluation.", "",
             "| Model | Epoch | Updates | Test Top-1 error (%) | Test Top-5 error (%) | Params | Complete |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        lines.append(f"| {row['model']} | {row['epoch']} | {row['step']} | {row['test_top1_error']:.3f} | {row['test_top5_error']:.3f} | {row['params']:,} | {row['complete']} |")
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if len(rows) == 3 and all(row["complete"] for row in rows):
        render_table(["Model", "Top-1 error (%)", "Top-5 error (%)", "Params"],
                     [[row["model"], f"{row['test_top1_error']:.3f}", f"{row['test_top5_error']:.3f}", f"{row['params']:,}"] for row in rows],
                     "CIFAR-10: ResNet-34 shortcut comparison",
                     "Full test split | Single-view evaluation | Fixed training budget",
                     output / "comparison.png")


def train_option(args, option, data, device, checkpoint_root):
    directory = args.output / option
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_root / option / "last.pt"
    model = create_model(option, args.seed).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(args.seed)
    dependencies = ("src/resnet34_shortcuts.py", "src/resnet_family.py", "scripts/train_resnet34_abc.py",
                    "scripts/zhou_cifar10_experiment.py", "scripts/zhou_plot_comparison.py")
    config = dict(option=option, seed=args.seed, steps=args.steps, batch_size=args.batch_size,
                  eval_batch_size=args.eval_batch_size, lr=0.1, milestones=[32000, 48000],
                  momentum=0.9, weight_decay=1e-4, torch=str(torch.__version__), cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(device), precision="FP32; TF32 disabled; deterministic",
                  params=sum(parameter.numel() for parameter in model.parameters()),
                  data_dir=str(args.data_dir.resolve()), output=str(args.output.resolve()), mean_sha256=data.mean_hash,
                  preprocessing="RGB 0..255, training pixel mean, pad4/flip/crop32; unaugmented evaluation",
                  sources={path: sha256(ROOT / path) for path in dependencies})
    step, epoch, history = 0, 0, []
    if checkpoint.exists():
        if not args.resume:
            raise RuntimeError(f"Checkpoint exists: {checkpoint}; use --resume")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError(f"Resume configuration/source mismatch: {option}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["data_rng"])
        step, epoch, history = saved["step"], saved["epoch"], saved["history"]
        del saved
    elif (directory / "config.json").exists():
        raise RuntimeError("Existing output without checkpoint; choose a new output directory")
    write_json(directory / "config.json", config)
    if history:
        write_json(directory / "history.json", history)
    images, labels = data.splits["train"]
    print(f"ResNet-34{option}: {config['params']:,} parameters; starting at epoch {epoch}, update {step}", flush=True)
    rounds = 0
    while step < args.steps:
        start_time = time.perf_counter()
        model.train()
        order = torch.randperm(len(labels), generator=generator).to(device)
        torch.cuda.reset_peak_memory_stats(device)
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            inputs = augment_batch(images[indices], data.mean, generator)
            rate = learning_rate(step)
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(inputs), labels[indices])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            step += 1
            if step % 25 == 0 or step == args.steps:
                print(f"{option} | epoch {epoch + 1} | update {step:,}/{args.steps:,} ({100 * step / args.steps:.2f}%) | lr {rate:g}", flush=True)
            if step == args.steps:
                break
        epoch += 1
        metrics = {}
        for split, (split_images, split_labels) in data.splits.items():
            measured = evaluate(model, split_images, split_labels, data.mean, args.eval_batch_size)
            metrics.update({f"{split}_{key}": value for key, value in measured.items()})
        row = dict(epoch=epoch, step=step, lr=rate, **metrics,
                   seconds=time.perf_counter() - start_time,
                   peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20)
        if not all(math.isfinite(value) for value in row.values()):
            raise RuntimeError("Nonfinite metrics")
        history.append(row)
        save_checkpoint(checkpoint, dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                        data_rng=generator.get_state(), step=step, epoch=epoch, history=history))
        write_json(directory / "history.json", history)
        print(json.dumps({"option": option, **row}), flush=True)
        summarize(args.output)
        rounds += 1
        if (args.output / "STOP_AFTER_EPOCH").exists():
            return False
        if args.max_epochs and rounds >= args.max_epochs:
            return step == args.steps
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results/resnet34_abc_seed1")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints/resnet34_abc")
    parser.add_argument("--variants", nargs="+", choices=("A", "B", "C"), default=["A", "B", "C"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=64000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=0, help="Stop after N additional epochs of each selected model; 0 means full budget")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_batch_size) < 1 or args.max_epochs < 0 or not 0 <= args.seed < 2**32:
        parser.error("Invalid numeric argument")
    if len(set(args.variants)) != len(args.variants):
        parser.error("Duplicate variants")
    if (args.output / "STOP_AFTER_EPOCH").exists():
        parser.error("Remove STOP_AFTER_EPOCH before resuming")
    device = configure()
    run_id = hashlib.sha256(str(args.output.resolve()).encode()).hexdigest()[:12]
    checkpoint_root = args.checkpoints / run_id
    args.output.mkdir(parents=True, exist_ok=True)
    with run_lock(checkpoint_root):
        try:
            data = Data(args.data_dir, device)
            write_json(args.output / "status.json", {"state": "running", "pid": os.getpid()})
            complete = True
            for option in args.variants:
                finished = train_option(args, option, data, device, checkpoint_root)
                complete = complete and finished
                if (args.output / "STOP_AFTER_EPOCH").exists():
                    break
            summarize(args.output)
            write_json(args.output / "status.json", {"state": "complete_selected" if complete else "paused", "variants": args.variants})
        except BaseException as error:
            write_json(args.output / "status.json", {"state": "stopped", "reason": repr(error)})
            raise


if __name__ == "__main__":
    main()
