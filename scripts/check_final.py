"""Re-evaluate all twelve 5080 final checkpoints with the original, unaugmented test loader."""

import os, json, sys, csv, time, hashlib, argparse
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch, numpy as np
from src.resnet import create_model
from src.data import make_loaders
from torch.serialization import safe_globals


def rd(p):
    return json.loads(p.read_bytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    ap.add_argument("--out", type=Path, default=Path("checkpoints/recheck"))
    ap.add_argument("--seed1-dir", required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    repo = args.repo
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    _, loader = make_loaders(args.data_dir, batch_size=128, seed=1, num_workers=0)
    batches = list(loader)
    assert sum(len(y) for _, y in batches) == 10000
    checks = []
    for seed in [2, 3, 1]:
        preds = {}
        for m in ["resnet20", "resnet56", "plain20", "plain56"]:
            suffix = Path("paired5080") / f"seed{seed}" if seed > 1 else Path("seed1")
            cp = (
                repo
                / "checkpoints"
                / (suffix if seed > 1 else Path(args.seed1_dir))
                / m
                / "last.pt"
            )
            root = repo / "results" / suffix / m
            final = rd(root / "complete.json")["final"]
            with safe_globals(
                [
                    torch.torch_version.TorchVersion,
                    np._core.multiarray._reconstruct,
                    np.ndarray,
                    np.dtype,
                    type(np.dtype("uint32")),
                ]
            ):
                state = torch.load(cp, map_location="cpu", weights_only=True)
            assert (
                state["step"] == 64000
                and state["config"]["seed"] == seed
                and state["config"]["model"] == m
            )
            model = create_model(m, seed)
            model.load_state_dict(state["model"])
            model.cuda().eval()
            with torch.inference_mode():
                out = []
                for x, y in batches:
                    t = time.monotonic()
                    yp = model(x.cuda()).argmax(1).cpu()
                    out.append(yp)
                    time.sleep(2.0 * (time.monotonic() - t))
            truth = torch.cat([y for x, y in batches])
            preds[m] = torch.cat(out)
            err = int((truth != preds[m]).sum())
            assert err == round(final["test_error"] * 100), (seed, m, err, final)
            checks.append(
                dict(
                    seed=seed,
                    model=m,
                    step=64000,
                    checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),
                    test_count=len(truth),
                    wrong=err,
                    test_error=err / 100,
                    logged=final["test_error"],
                    match=True,
                )
            )
            print("OK", seed, m, err, flush=True)
            (args.out / "recheck.json").write_text(json.dumps(checks, indent=2))
            del model, state
        a = truth != preds["resnet20"]
        b = truth != preds["resnet56"]
        counts = [
            dict(
                label=label,
                **{m: int(((truth != v) & (truth == i)).sum()) for m, v in preds.items()},
            )
            for i, label in enumerate(loader.dataset.classes)
        ]
        pairs = {
            "wrong_only_20": int((a & ~b).sum()),
            "wrong_only_56": int((~a & b).sum()),
            "both_wrong": int((a & b).sum()),
            "both_correct": int((~a & ~b).sum()),
            "class_mistakes": counts,
        }
        (args.out / f"seed{seed}_pairs.json").write_text(json.dumps(pairs, indent=2))


if __name__ == "__main__":
    main()
