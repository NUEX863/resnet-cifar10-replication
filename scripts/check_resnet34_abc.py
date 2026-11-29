"""Synthetic checks for shortcut topology, pairing, top-k metrics and GPU updates."""

import gc
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import torch
from torch import nn

from src.resnet_family import ResidualBlock
from src.resnet34_shortcuts import ZeroPadShortcut, create_model
from scripts.train_resnet34_abc import evaluate, wrong_counts, train_option
from scripts.zhou_cifar10_experiment import configure, save_checkpoint


def main():
    device = configure()
    values = torch.arange(10, dtype=torch.float32).repeat(5, 1)
    labels = torch.tensor([9, 5, 4, 0, 8])
    assert tuple(value.item() for value in wrong_counts(values, labels)) == (4, 2)
    metrics = evaluate(nn.Flatten(1), values[:, :, None, None], labels, torch.zeros(10, 1, 1), 2)
    assert metrics["top1_error"] == 80 and metrics["top5_error"] == 40 and metrics["count"] == 5
    inputs = torch.arange(4 * 5 * 5).reshape(1, 4, 5, 5).float()
    output = ZeroPadShortcut(4, 8, 2)(inputs)
    assert torch.equal(output[:, 2:6], inputs[:, :, ::2, ::2])
    assert torch.count_nonzero(output[:, :2]) == 0 and torch.count_nonzero(output[:, 6:]) == 0
    before = torch.random.get_rng_state().clone()
    reference = create_model("B")
    assert torch.equal(before, torch.random.get_rng_state())
    reference_state = reference.state_dict()
    results = []
    data_reserve = torch.empty(60000, 3, 32, 32, dtype=torch.uint8, device=device)
    for option, expected_projections in (("A", 0), ("B", 3), ("C", 16)):
        model = create_model(option)
        blocks = [module for module in model.modules() if isinstance(module, ResidualBlock)]
        assert len(blocks) == 16
        projections = sum(any(isinstance(module, nn.Conv2d) for module in block.shortcut.modules()) for block in blocks)
        assert projections == expected_projections
        for name, value in model.state_dict().items():
            if ".shortcut." not in name:
                assert torch.equal(value, reference_state[name]), name
            elif option == "C" and name in reference_state:
                assert torch.equal(value, reference_state[name]), name
        model = model.to(device).train()
        optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(123)
        batch = (torch.rand(128, 3, 32, 32, generator=generator) * 255 - 127).to(device)
        targets = torch.arange(128, device=device) % 10
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        logits = model(batch)
        assert logits.shape == (128, 10)
        loss = nn.functional.cross_entropy(logits, targets)
        assert torch.isfinite(loss)
        loss.backward()
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        optimizer.step()
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                assert module.num_batches_tracked.item() == 1
        with TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "last.pt"
            save_checkpoint(checkpoint, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), data_rng=generator.get_state()))
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
            assert saved["optimizer"]["state"]
            for name, value in model.state_dict().items():
                assert torch.equal(value.cpu(), saved["model"][name]), name
            restored_generator = torch.Generator()
            restored_generator.set_state(saved["data_rng"])
            assert torch.equal(torch.rand(5, generator=generator), torch.rand(5, generator=restored_generator))
            del saved
        model.eval()
        with torch.inference_mode():
            assert torch.isfinite(model(batch)).all()
        torch.cuda.synchronize(device)
        result = dict(option=option, params=sum(parameter.numel() for parameter in model.parameters()),
                      projections=projections, batch_size=128, status="passed",
                      peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
                      seconds=round(time.perf_counter() - start, 3))
        results.append(result)
        print(json.dumps(result), flush=True)
        del model, optimizer, blocks, batch, logits, loss, parameter, module
        gc.collect()
        torch.cuda.empty_cache()
    del reference, reference_state, data_reserve, value
    gc.collect()
    torch.cuda.empty_cache()
    generator = torch.Generator().manual_seed(99)
    images = torch.randint(0, 256, (5, 3, 32, 32), dtype=torch.uint8, generator=generator).to(device)
    labels = torch.arange(5, device=device)
    data = SimpleNamespace(mean=torch.full((3, 32, 32), 127.0, device=device), mean_hash="synthetic",
                           splits={"train": (images, labels), "test": (images[:3], labels[:3])})
    with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
        base = Path(temporary)
        args = SimpleNamespace(output=base / "resumed", seed=1, steps=5, batch_size=2, eval_batch_size=2,
                               data_dir=base, resume=False, max_epochs=1)
        args.output.mkdir()
        assert not train_option(args, "A", data, device, base / "checkpoints_resume")
        args.resume, args.max_epochs = True, 0
        assert train_option(args, "A", data, device, base / "checkpoints_resume")
        resumed = torch.load(base / "checkpoints_resume/A/last.pt", weights_only=True, map_location="cpu")
        args.output, args.resume = base / "uninterrupted", False
        args.output.mkdir()
        assert train_option(args, "A", data, device, base / "checkpoints_full")
        full = torch.load(base / "checkpoints_full/A/last.pt", weights_only=True, map_location="cpu")
        assert resumed["step"] == full["step"] == 5
        assert resumed["epoch"] == full["epoch"] == 2
        for name in full["model"]:
            assert torch.equal(full["model"][name], resumed["model"][name]), name
        assert torch.equal(full["data_rng"], resumed["data_rng"])
        assert full["history"][-1]["test_count"] == 3
    print("Synthetic trainer resume exactly matches uninterrupted model and data RNG", flush=True)
    destination = Path("results/resnet34_abc_checks.json")
    destination.write_text(json.dumps(dict(scope="Synthetic checks only; no real dataset training", gpu=torch.cuda.get_device_name(),
                                          resume_equivalence="passed", results=results), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
