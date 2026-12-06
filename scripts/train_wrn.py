"""Train WRN-16 sequentially: default k=2 then k=4; k=6/8 require --widths.

Training only starts when this entry point is explicitly invoked. Existing
ResNet input data and pixel mean are verified automatically. Ctrl+C saves
after the current optimizer step completes.
"""

import argparse
import gc
import hashlib
import os
from pathlib import Path
import platform
import signal
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn import functional as F

from src.wide_resnet import create_wrn
from src.wrn_data import PixelMeanCIFAR10, augment_batch
from src.wrn_utils import CONFIG_PATH, ROOT, read_json, run_lock, sha256, write_json

STOP_REQUESTED = False


def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print("\nStop requested; finishing the current batch/evaluation and saving a resumable checkpoint.", flush=True)


def learning_rate(completed_updates, recipe):
    return recipe["learning_rate"] * recipe["learning_rate_factor"] ** sum(
        completed_updates >= milestone for milestone in recipe["milestones_completed_updates"])


def make_optimizer(model, recipe, completed_updates=0):
    return torch.optim.SGD(model.parameters(), lr=learning_rate(completed_updates, recipe),
                           momentum=recipe["momentum"], dampening=recipe["dampening"],
                           weight_decay=recipe["weight_decay"], nesterov=recipe["nesterov"])


def set_learning_rate(optimizer, completed_updates, recipe):
    """Change LR before the next update, preserving accumulated momentum."""
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(completed_updates, recipe)


@torch.inference_mode()
def evaluate(model, data, split, device, batch_size):
    model.eval()
    count = len(data.splits[split][1])
    wrong, loss_sum = 0, 0.0
    for start in range(0, count, batch_size):
        x, y = data.batch(split, slice(start, start + batch_size), device)
        logits = model(x)
        loss = F.cross_entropy(logits, y, reduction="sum")
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite evaluation loss; refusing to report a score")
        wrong += (logits.argmax(1) != y).sum().item()
        loss_sum += loss.item()
    return {"count": count, "wrong": wrong, "error": 100.0 * wrong / count, "loss": loss_sum / count}


def save_checkpoint(path, config, model, optimizer, state, generator):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save({"config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "state": state, "data_rng": generator.get_state(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else []}, temporary)
    os.replace(temporary, path)


def publish_progress(directory, config, state):
    write_json(directory / "history.json", state["history"])
    active = state["active"]
    progress = dict(model=config["model"], completed_epochs=state["completed_epochs"],
                    target_updates=config["recipe"]["steps"], updates=state["updates"],
                    latest_evaluated_epoch=state["history"][-1]["epoch"] if state["history"] else None,
                    active_epoch=active["epoch"] if active else None,
                    active_samples=active["count"] if active else 0,
                    complete=state["updates"] == config["recipe"]["steps"])
    if state["history"]:
        rows = state["history"]
        progress.update(latest_test_error=rows[-1]["test_error"],
                        mean_epoch_seconds=sum(r["seconds"] for r in rows) / len(rows),
                        training_seconds=sum(r["train_seconds"] for r in rows))
    write_json(directory / "progress.json", progress)


def train_width(args, k, recipe, data, device, checkpoint_root):
    directory = args.output / f"wrn16_{k}"
    checkpoint = checkpoint_root / f"wrn16_{k}" / "last.pt"
    dependencies = ["src/wide_resnet.py", "src/wrn_data.py", "src/wrn_utils.py",
                    "scripts/train_wrn.py", "configs/wrn_cifar10.json"]
    model = create_wrn(k, recipe["seed"]).to(device)
    config = {
        "model": f"WRN-16-{k}", "width": k, "recipe": recipe,
        "params": sum(p.numel() for p in model.parameters()), "preprocessing_sha256": data.manifest_hash,
        "input_manifest": data.manifest,
        "source_hashes": {name: sha256(ROOT / name) for name in dependencies},
        "reference_manifest_sha256": sha256(ROOT / "references/wrn_original/manifest.json"),
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "python": platform.python_version(), "checkpoint": str(checkpoint.resolve()),
        "initialization": "Conv He fan_in normal; BN gamma U(0,1), beta=0; FC U(-1/sqrt(in),1/sqrt(in)), bias=0",
        "data_rng": "Independent CPU generator, seeded once with seed 1; continuous permutation/augmentation draws as in baseline",
    }
    optimizer = make_optimizer(model, recipe)
    generator = torch.Generator().manual_seed(recipe["seed"])
    state = dict(completed_epochs=0, updates=0, active=None, history=[])
    if checkpoint.exists():
        if not args.resume:
            raise RuntimeError(f"Checkpoint exists: {checkpoint}. Use --resume or a new --output.")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Resume configuration, source, data or environment mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["data_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        state = saved["state"]
        del saved
    elif directory.exists() and any(directory.iterdir()):
        raise RuntimeError(f"Output exists without its checkpoint: {directory}; choose a new --output")
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "config.json", config)
    publish_progress(directory, config, state)
    started_at_epoch = state["completed_epochs"]
    count = len(data.splits["train"][1])
    batch_size = recipe["batch_size"]
    usable = count
    batches_per_epoch = (count + batch_size - 1) // batch_size
    print(f"{config['model']}: {config['params']:,} params; updates {state['updates']}/{recipe['steps']}", flush=True)
    while state["updates"] < recipe["steps"]:
        if state["active"] is None:
            epoch = state["completed_epochs"] + 1
            state["active"] = dict(epoch=epoch, order=torch.randperm(count, generator=generator),
                                   next_index=0, count=0, wrong=0, loss_sum=0.0,
                                   train_seconds=0.0, peak_allocated_mib=0.0)
        active = state["active"]
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start_time = time.perf_counter()
        for start in range(active["next_index"], usable, batch_size):
            x, y = data.batch("train", active["order"][start:start + batch_size].numpy(), device)
            x = augment_batch(x, generator)
            set_learning_rate(optimizer, state["updates"], recipe)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss; last saved checkpoint remains intact")
            loss.backward()
            optimizer.step()
            active["loss_sum"] += loss.item() * len(y)
            active["wrong"] += (logits.detach().argmax(1) != y).sum().item()
            active["count"] += len(y)
            active["next_index"] = start + len(y)
            state["updates"] += 1
            if state["updates"] % 50 == 0:
                print(f"{config['model']} | epoch {active['epoch']} | update {state['updates']}/{recipe['steps']} | batch {(active['count'] + batch_size - 1) // batch_size}/{batches_per_epoch} | lr {optimizer.param_groups[0]['lr']:g}", flush=True)
            if STOP_REQUESTED or state["updates"] == recipe["steps"]:
                break
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            active["peak_allocated_mib"] = max(active["peak_allocated_mib"], torch.cuda.max_memory_allocated(device) / 2**20)
        active["train_seconds"] += time.perf_counter() - start_time
        if active["next_index"] < usable and state["updates"] < recipe["steps"]:
            save_checkpoint(checkpoint, config, model, optimizer, state, generator)
            publish_progress(directory, config, state)
            return False
        evaluation_start = time.perf_counter()
        test = evaluate(model, data, "test", device, recipe["eval_batch_size"])
        row = dict(epoch=active["epoch"], updates=state["updates"], lr=optimizer.param_groups[0]["lr"],
                   epoch_fraction=state["completed_epochs"] + active["count"] / count,
                   full_epoch=active["next_index"] == usable,
                   online_train_count=active["count"], online_train_error=100 * active["wrong"] / active["count"],
                   online_train_loss=active["loss_sum"] / active["count"],
                   train_seconds=active["train_seconds"], peak_allocated_mib=active["peak_allocated_mib"],
                   **{f"test_{name}": value for name, value in test.items()})
        train = evaluate(model, data, "train", device, recipe["eval_batch_size"])
        row.update({f"train_{name}": value for name, value in train.items()})
        row["evaluation_seconds"] = time.perf_counter() - evaluation_start
        row["seconds"] = row["train_seconds"] + row["evaluation_seconds"]
        state["history"].append(row)
        if row["full_epoch"]:
            state["completed_epochs"] = active["epoch"]
        state["active"] = None
        save_checkpoint(checkpoint, config, model, optimizer, state, generator)
        publish_progress(directory, config, state)
        print(f"{config['model']} | epoch {row['epoch']} | update {row['updates']}/{recipe['steps']} | train error {row['train_error']:.2f}%, test error {row['test_error']:.2f}% | train {row['train_seconds']:.1f}s, eval {row['evaluation_seconds']:.1f}s | peak {row['peak_allocated_mib']:.0f} MiB", flush=True)
        if state["updates"] == recipe["steps"]:
            break
        if STOP_REQUESTED or (args.output / "STOP_AFTER_EPOCH").exists():
            return False
        if args.stop_after_epochs and state["completed_epochs"] - started_at_epoch >= args.stop_after_epochs:
            return state["updates"] == recipe["steps"]
    del model, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", nargs="+", type=int, choices=(2, 4, 6, 8), default=[2, 4])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results/wrn_resnet_protocol_seed1")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints/wrn_resnet_protocol_seed1")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-epochs", type=int, default=0,
                        help="Pause the queue after N additional epochs of the active model (0: full run)")
    args = parser.parse_args()
    if len(set(args.widths)) != len(args.widths) or args.stop_after_epochs < 0:
        parser.error("Duplicate widths or negative stop-after-epochs")
    if (args.output / "STOP_AFTER_EPOCH").exists():
        parser.error("Remove STOP_AFTER_EPOCH before starting/resuming")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; no implicit CPU training fallback")
    recipe = read_json(CONFIG_PATH)
    if (recipe["depth"], recipe["num_classes"], recipe["dropout"], recipe["steps"], recipe["batch_size"]) != (16, 10, 0, 64000, 128):
        parser.error("This experiment fixes depth=16, classes=10, dropout=0, steps=64000, batch_size=128")
    if recipe["train_drop_last"] or recipe["reset_momentum_at_milestones"] or recipe["optimizer"] != "SGD":
        parser.error("This implementation requires SGD, include-last batches and continuous momentum")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    signal.signal(signal.SIGINT, request_stop)
    run_id = hashlib.sha256(str(args.output.resolve()).encode()).hexdigest()[:12]
    checkpoint_root = args.checkpoints / run_id
    with run_lock(args.output):
        try:
            data = PixelMeanCIFAR10(args.data_dir, recipe["preprocessing"])
            write_json(args.output / "status.json", {"state": "running", "widths": args.widths, "pid": os.getpid()})
            complete = True
            for k in args.widths:
                if STOP_REQUESTED:
                    complete = False
                    break
                if not train_width(args, k, recipe, data, device, checkpoint_root):
                    complete = False
                    break
                if STOP_REQUESTED or (args.output / "STOP_AFTER_EPOCH").exists():
                    complete = k == args.widths[-1]
                    break
            write_json(args.output / "status.json", {"state": "complete_selected" if complete else "paused", "widths": args.widths})
        except BaseException as error:
            write_json(args.output / "status.json", {"state": "stopped", "reason": repr(error)})
            raise
        from scripts.plot_wrn import report
        report(args.output, ROOT / "results/zhou_seed1_20261115")


if __name__ == "__main__":
    main()
