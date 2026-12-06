"""WRN B(3,3), preactivation, without dropout, for 32x32 CIFAR-10.

Adapted from Sergey Zagoruyko and Nikos Komodakis' Torch implementation.
Source: references/wrn_original/wide-residual-networks/models/wide-resnet.lua.
Copyright and BSD license: references/wrn_original/wide-residual-networks/LICENSE.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

EXPECTED_PARAMS = {2: 691674, 4: 2748890, 6: 6172122, 8: 10961370}


class WideBasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels, eps=1e-5, momentum=0.1)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.projection = (nn.Conv2d(in_channels, out_channels, 1, stride, bias=False)
                           if in_channels != out_channels or stride != 1 else None)

    def forward(self, x):
        activated = F.relu(self.bn1(x), inplace=False)
        # A projection receives the preactivated input, just as in the Lua block.
        shortcut = x if self.projection is None else self.projection(activated)
        residual = self.conv2(F.relu(self.bn2(self.conv1(activated)), inplace=False))
        return shortcut + residual


class WideResNet16(nn.Module):
    def __init__(self, widen_factor):
        super().__init__()
        if widen_factor not in EXPECTED_PARAMS:
            raise ValueError("This experiment supports k=2, 4, 6, 8")
        self.widen_factor = widen_factor
        self.stem = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        channels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]
        self.stages = nn.Sequential(*[
            nn.Sequential(WideBasicBlock(channels[i], channels[i + 1], 1 if i == 0 else 2),
                          WideBasicBlock(channels[i + 1], channels[i + 1]))
            for i in range(3)
        ])
        self.bn = nn.BatchNorm2d(channels[-1], eps=1e-5, momentum=0.1)
        self.fc = nn.Linear(channels[-1], 10)
        self.reset_parameters()
        actual = sum(p.numel() for p in self.parameters())
        if actual != EXPECTED_PARAMS[widen_factor]:
            raise RuntimeError(f"Unexpected parameter count: {actual}")

    def reset_parameters(self):
        # Match Torch nn defaults plus utils.MSRinit and utils.FCinit.
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.uniform_(module.weight, 0.0, 1.0)
                nn.init.zeros_(module.bias)
                module.reset_running_stats()
            elif isinstance(module, nn.Linear):
                bound = 1.0 / math.sqrt(module.in_features)
                nn.init.uniform_(module.weight, -bound, bound)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 32, 32):
            raise ValueError("Expected input shape N x 3 x 32 x 32")
        x = self.stages(self.stem(x))
        x = F.relu(self.bn(x), inplace=False)
        return self.fc(F.avg_pool2d(x, 8).flatten(1))


def create_wrn(widen_factor, seed=1):
    # Each model starts from the same seed, independent of the queue order.
    torch.manual_seed(seed)
    return WideResNet16(widen_factor)
