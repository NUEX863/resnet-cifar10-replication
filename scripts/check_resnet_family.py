"""Synthetic forward/backward/SGD checks; not dataset accuracy measurements.

Run from repository root: python -m scripts.check_resnet_family
"""

import argparse
import gc
import json
from pathlib import Path
import time

import torch
from torch import nn

from src.resnet_family import Bottleneck, create_model


def check_model(depth, dataset, variant, device):
    size, classes = (224, 1000) if dataset == "imagenet" else (32, 10)
    model = create_model(depth, dataset=dataset, variant=variant).to(device)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    generator = torch.Generator().manual_seed(123)
    inputs = torch.randn(2, 3, size, size, generator=generator).to(device)
    labels = torch.tensor([0, 1], device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    previous = model.fc.weight.detach().clone()
    observed = {}

    def capture(name):
        def hook(_module, _inputs, output):
            observed[name] = list(output.shape)
        return hook

    handles = [getattr(model, f"layer{index}").register_forward_hook(capture(f"layer{index}"))
               for index in range(1, 5)]
    outputs = model(inputs)
    for handle in handles:
        handle.remove()
    assert outputs.shape == (2, classes)
    assert torch.isfinite(outputs).all()
    expansion = 1 if depth in (18, 34) else 4
    stage_size = 56 if dataset == "imagenet" else 32
    for index, channels in enumerate((64, 128, 256, 512), 1):
        assert observed[f"layer{index}"] == [2, channels * expansion, stage_size, stage_size]
        stage_size //= 2
    loss = nn.functional.cross_entropy(outputs, labels)
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            assert layer.num_batches_tracked.item() == 1
    optimizer.step()
    assert not torch.equal(previous, model.fc.weight)
    for parameter in model.parameters():
        assert torch.isfinite(parameter).all()
    model.eval()
    with torch.inference_mode():
        assert torch.isfinite(model(inputs)).all()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    result = dict(depth=depth, dataset=dataset, variant=variant, batch_size=2,
                  output_shape=list(outputs.shape), stage_shapes=observed,
                  parameters=sum(parameter.numel() for parameter in model.parameters()),
                  seconds=round(time.perf_counter() - start, 3),
                  peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
                  if device.type == "cuda" else None, status="passed")
    del model, optimizer, inputs, outputs, loss, previous, parameter, layer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("results/resnet_family_checks.json"))
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu")
    for variant in ("v1", "v1.5"):
        block = Bottleneck(64, 32, stride=2, variant=variant).eval()
        with torch.inference_mode():
            assert block(torch.ones(2, 64, 9, 9)).shape == (2, 128, 5, 5)
        assert block.left[0].stride == ((2, 2) if variant == "v1" else (1, 1))
        assert block.left[3].stride == ((2, 2) if variant == "v1.5" else (1, 1))
    report = dict(torch_version=torch.__version__, device=str(device),
                  hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                  scope="Synthetic FP32 forward, backward, one SGD update and evaluation; no dataset training",
                  results=[])
    for dataset in ("imagenet", "cifar10"):
        for depth in (18, 34, 50, 101, 152):
            result = check_model(depth, dataset, "v1.5", device)
            report["results"].append(result)
            print(json.dumps(result), flush=True)
    report["results"].append(check_model(50, "imagenet", "v1", device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
