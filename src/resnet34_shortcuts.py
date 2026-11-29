"""CIFAR-10 adaptation of the ResNet-34 A/B/C shortcut comparison.

Four stages (3,4,6,3), widths (64,128,256,512), 3x3 stride-1 stem,
no initial max pool, 10-class head. Main-branch initialization follows
resnet_family; all three options have exactly matching main-branch states.
Projection shortcuts include Conv1x1 + BN, without an extra ReLU.
"""

import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from src.resnet_family import ResidualBlock, create_model as create_family


class ZeroPadShortcut(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.stride = stride
        extra = out_channels - in_channels
        if stride not in (1, 2) or extra < 0:
            raise ValueError("Unsupported Option A dimensions")
        self.padding = (0, 0, 0, 0, extra // 2, extra - extra // 2)

    def forward(self, inputs):
        return F.pad(inputs[:, :, ::self.stride, ::self.stride], self.padding)


def create_model(option, seed=1):
    if option not in ("A", "B", "C"):
        raise ValueError("option must be A, B or C")
    model = create_family(34, dataset="cifar10", seed=seed)
    for name, block in model.named_modules():
        if not isinstance(block, ResidualBlock):
            continue
        convolution = block.left[0]
        in_channels, out_channels = convolution.in_channels, convolution.out_channels
        stride = convolution.stride[0]
        if option == "A" and not isinstance(block.shortcut, nn.Identity):
            block.shortcut = ZeroPadShortcut(in_channels, out_channels, stride)
        elif option == "C" and isinstance(block.shortcut, nn.Identity):
            digest = hashlib.sha256(f"{seed}:{name}:projection".encode()).digest()
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                torch.random.default_generator.manual_seed(int.from_bytes(digest[:8], "little"))
                projection = nn.Conv2d(in_channels, out_channels, 1, stride, bias=False)
                nn.init.kaiming_normal_(projection.weight, mode="fan_out", nonlinearity="relu")
                block.shortcut = nn.Sequential(projection, nn.BatchNorm2d(out_channels))
    model.shortcut_option = option
    return model
